# SGLang MoE Runner 技术文档: DeepGEMM vs Triton

## 1. 整体架构概览

SGLang 的 MoE 层执行分为三个阶段：**Dispatch → Compute → Combine**，分别由 `Dispatcher`、`MoeRunner` 和 `Dispatcher` 负责。

```
Model.forward(hidden_states, router_logits)
  │
  ├── TopK 路由: topk_output = (topk_weights, topk_ids, ...)
  │
  ├── FusedMoE.forward(hidden_states, topk_output)
  │     │
  │     ├── (1) dispatcher.dispatch(hidden_states, topk_output) → DispatchOutput
  │     │     - Standard: 可选 all-gatherv，本地 expert ID 重映射
  │     │     - DeepEP Normal: FP8 量化 → 通信 → 接收 token
  │     │     - DeepEP LL: 低延迟通信 → 接收 token + masked_m
  │     │
  │     ├── (2) run_moe_core(dispatch_output) → CombineInput
  │     │     │  = quant_method.apply(layer, dispatch_output)
  │     │     │
  │     │     ├── 构建 MoeQuantInfo (权重、scale 等元数据)
  │     │     │
  │     │     └── self.runner.run(dispatch_output, quant_info)
  │     │           │
  │     │           ├── [Fused 路径]: fused_func() 直接返回 CombineInput
  │     │           │     (例: "none"→"triton" 的 fused_experts_none_to_triton)
  │     │           │
  │     │           └── [Split 路径]: 三步管线
  │     │                 a) pre_permute: DispatchOutput → RunnerInput (格式转换)
  │     │                 b) runner_core.run: RunnerInput → RunnerOutput (专家 GEMM 计算)
  │     │                 c) post_permute: RunnerOutput → CombineInput (格式转换 + 加权合并)
  │     │
  │     └── (3) dispatcher.combine(combine_input) → final_hidden_states
  │           - Standard: 可选 reduce-scatterv，否则直接返回
  │           - DeepEP: 通信合并
  │
  └── 返回 final_hidden_states
```

### 1.1 MoeRunner 执行路径选择

`MoeRunner` 通过全局注册表选择执行路径：

| (a2a_backend, runner_backend) | 执行类型 | 注册函数 |
|---|---|---|
| `("none", "triton")` | **Fused** | `fused_experts_none_to_triton` |
| `("none", "marlin")` | **Fused** | `fused_experts_none_to_marlin` |
| `("standard", "triton")` | Split | pre_permute → TritonRunnerCore.run → post_permute |
| `("standard", "deep_gemm")` | Split | pre_permute → DeepGemmRunnerCore.run → post_permute |
| `("deepep_ll", "deep_gemm")` | Split | pre_permute → DeepGemmRunnerCore.run → post_permute |
| `("deepep_normal", "deep_gemm")` | Split | pre_permute → DeepGemmRunnerCore.run → post_permute |

**关键点**: Standard + Triton 组合走 **Fused** 路径 (直接调用 `fused_experts_impl`)，而 Standard + DeepGEMM 走 **Split** 路径 (pre_permute → run → post_permute)。

---

## 2. 输入布局对比

两个 backend 接收相同的 `DispatchOutput`，但将其转换为完全不同的 `RunnerInput` 格式。

### 2.1 原始输入: StandardDispatchOutput

```python
class StandardDispatchOutput(NamedTuple):
    hidden_states: torch.Tensor       # [num_tokens, hidden_dim]  bf16/fp16
    hidden_states_scale: torch.Tensor # [num_tokens, num_scale_groups]  fp8 时有值
    topk_output: StandardTopKOutput   # (topk_weights, topk_ids, _)
```

### 2.2 Triton RunnerInput: 排序+对齐的 2D 平面布局

```
TritonRunnerInput:
┌─────────────────────────────────────────────────────────────────┐
│ hidden_states:      [num_tokens, K]          ← 原始输入不变     │
│ topk_weights:       [num_tokens, topk]                         │
│ topk_ids:           [num_tokens, topk]                         │
│ sorted_token_ids:   [total_padded_tokens]   ← 排序+填充后的索引 │
│ expert_ids:         [num_m_blocks]          ← 每 M-block 的专家 │
│ num_tokens_post_padded: [1]                ← 填充后总 token 数  │
└─────────────────────────────────────────────────────────────────┘
```

**Token 排列方式**: 通过 `moe_align_block_size` 将 token 按专家排序，并填充到 `BLOCK_SIZE_M` 的倍数:

```
原始 topk_ids (num_tokens=4, topk=3, E=4, BLOCK_SIZE_M=4):
  Token 0: [2, 3, 4]   → 展平索引 0,1,2
  Token 1: [1, 2, 4]   → 展平索引 3,4,5
  Token 2: [1, 3, 4]   → 展平索引 6,7,8
  Token 3: [1, 2, 3]   → 展平索引 9,10,11

排序+填充后 sorted_token_ids:
  [3, 6, 9, PAD,    ← Expert 1 的 token (3个→填到4个)
   0, 4, 10, PAD,   ← Expert 2 的 token
   1, 7, 11, PAD,   ← Expert 3 的 token
   2, 5, 8, PAD]    ← Expert 4 的 token
  (PAD = num_tokens * topk = 12, 表示填充位置)

expert_ids = [1, 2, 3, 4]  (每个 M-block 对应的专家)
```

**隐藏状态不重排**: Triton 路径中 `hidden_states` 保持原始 `[num_tokens, K]` 布局，排序信息仅通过 `sorted_token_ids` 索引传递给 kernel，kernel 在运行时根据索引取对应的 token 行。

### 2.3 DeepGEMM RunnerInput: 按专家分组的 3D 布局 (Masked) 或 2D 连续布局 (Contiguous)

**Masked 布局** (Standard/DeepEP-LL dispatcher 使用):

```
DeepGemmRunnerInput (masked):
┌──────────────────────────────────────────────────────────────────┐
│ hidden_states:      [num_groups, m_max, K]  ← 按专家分组的 3D   │
│ hidden_states_scale:[num_groups, m_max, K//128]  (fp8 时)       │
│ use_masked_gemm:    True                                         │
│ masked_m:           [num_groups]             ← 每组有效 token 数 │
│ expected_m:         int                    ← 预期每组平均 token 数 │
└──────────────────────────────────────────────────────────────────┘

内存布局示意 (E=4, m_max=256):
  gateup_input[0, 0:masked_m[0], :] = Expert 0 的 token 隐藏状态
  gateup_input[1, 0:masked_m[1], :] = Expert 1 的 token 隐藏状态
  gateup_input[2, 0:masked_m[2], :] = Expert 2 的 token 隐藏状态
  gateup_input[3, 0:masked_m[3], :] = Expert 3 的 token 隐藏状态
  (每个专家组的 m_max 维度中，只有前 masked_m[e] 行是有效的)
```

**Contiguous 布局** (DeepEP-Normal dispatcher 使用):

```
DeepGemmRunnerInput (contiguous):
┌──────────────────────────────────────────────────────────────────┐
│ hidden_states:      [all_tokens, K]         ← 连续 2D，按专家排列│
│ hidden_states_scale:[all_tokens, K//128]    (fp8 时)             │
│ use_masked_gemm:    False                                        │
│ m_indices:          [all_tokens]           ← 每个 token 的专家 ID│
└──────────────────────────────────────────────────────────────────┘

内存布局:
  [expert_0_token_0, expert_0_token_1, ..., expert_1_token_0, ...]
  m_indices = [0, 0, ..., 1, 1, ..., 2, 2, ..., E-1, ...]
```

### 2.4 布局对比总结

| 特性 | Triton | DeepGEMM (Masked) | DeepGEMM (Contiguous) |
|------|--------|-------------------|----------------------|
| 输入形状 | `[num_tokens, K]` | `[E, m_max, K]` | `[all_tokens, K]` |
| Token 排列 | 原序，排序信息在索引中 | 按专家分组到 3D | 按专家连续排列 |
| 填充方式 | M-block 对齐填充 | 256 对齐填充 + masked_m 掩码 | 无填充 (紧凑排列) |
| 专家映射 | `sorted_token_ids` + `expert_ids` | 第 0 维就是专家 ID | `m_indices` 标记专家 |
| 权重索引 | kernel 内通过 `expert_ids[pid_m]` | 第 0 维直接索引 | `m_indices[token]` |
| 适用场景 | Standard dispatcher | Standard/DeepEP-LL | DeepEP-Normal |

---

## 3. Pre-Permute 详解

Pre-permute 负责 `DispatchOutput → RunnerInput` 的格式转换。

### 3.1 Triton: `fused_experts_none_to_triton` (Fused 路径)

**注意**: Standard + Triton 组合走的是 **Fused** 路径，没有显式的 pre_permute 函数。格式转换逻辑内嵌在 `fused_experts_impl` 中。

```python
# fused_moe.py: fused_experts_impl 内部的关键步骤

# Step 1: 获取 kernel 配置
config, (down_config, max_block_m) = get_config_func(M)

# Step 2: Token 排序 + 块对齐填充
sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
    curr_topk_ids,       # [tokens_in_chunk, topk]
    config["BLOCK_SIZE_M"],  # 通常是 32, 64 或 128
    E,                   # num_experts
)
# sorted_token_ids: 展平的 (token*topk + k) 索引，按专家排序，填充到 BLOCK_SIZE_M 倍数
# expert_ids: 每个 M-block 对应的专家 ID
# num_tokens_post_padded: 填充后的有效 token 总数
```

**`moe_align_block_size` 算法** (CUDA kernel `sgl_moe_align_block_size`):

1. 将 `topk_ids [num_tokens, topk]` 展平为 `[num_tokens * topk]`
2. 统计每个专家的 token 数 (直方图)
3. 每个专家的 token 数向上取整到 `block_size` 的倍数 (填充)
4. 按专家排序所有 token 索引
5. 在每个专家组末尾追加填充 token (值为 `num_tokens * topk`)

### 3.2 DeepGEMM: `pre_permute_standard_to_deep_gemm`

**调用**: `moe_ep_deepgemm_preprocess(topk_ids, num_local_experts, hidden_states, top_k, block_shape, output_dtype)`

```python
def moe_ep_deepgemm_preprocess(topk_ids, num_local_experts, hidden_states, top_k, block_shape, output_dtype):
    # Step 1: 稳定排序 topk_ids
    reorder_topk_ids, reorder_ids = torch.sort(topk_ids.view(-1), stable=True)
    # reorder_topk_ids: 排序后的专家 ID
    # reorder_ids: 排序后的原始位置

    # Step 2: 计算每个专家的起止位置 (段指针)
    seg_indptr = torch.zeros(num_local_experts + 1, ...)
    compute_seg_indptr_triton_kernel(...)  # 二分搜索找边界

    # Step 3: 计算每个专家的有效 token 数
    masked_m = torch.empty(num_local_experts, ...)
    compute_masked_m_triton_kernel(seg_indptr, masked_m)
    # masked_m[e] = seg_indptr[e+1] - seg_indptr[e]

    # Step 4: 计算填充后的 m_max (必须是 256 的倍数，DeepGEMM block_m 要求)
    m_max = (hidden_states.size(0) // 256 + 1) * 256
    expected_m = (topk_ids.numel() - 1) // num_local_experts + 1

    # Step 5: 分配 3D 输入缓冲区
    gateup_input = torch.empty(
        (num_local_experts, m_max, hidden_states.size(1)),
        dtype=output_dtype  # bf16 或 fp8
    )

    # Step 6: 计算 src2dst 重排索引
    src2dst = torch.empty(topk_ids.numel(), ...)
    deepgemm_compute_src2dst_triton_kernel[grid](
        topk_ids,           # 原始展平的专家 ID
        reorder_ids,        # 排序索引
        seg_indptr,         # 每个专家的起始位置
        src2dst,            # 输出: 映射 (token*topk+k) → 3D 位置
        m_max,
        topk_ids.numel(),
    )
    # src2dst[i] = expert_id * m_max + (在专家内的偏移)
    # 其中 i = token_idx * topk + topk_idx

    # Step 7: (fp8 时) 量化 hidden_states
    if is_fp8:
        hidden_states, scale = per_token_group_quant_fp8(hidden_states, block_k)
        gateup_input_scale = torch.empty(...)

    # Step 8: 填充 3D 缓冲区
    fill_gateup_input_triton_kernel[(num_tokens,)](
        hidden_states,
        scale,
        gateup_input,
        gateup_input_scale,
        src2dst,
        topk_ids,
        top_k,
        ...
    )
    # 对于每个 token 和其 top-k 专家:
    #   gateup_input[dst_idx // m_max, dst_idx % m_max, :] = hidden_states[token_idx, :]

    return (masked_m, expected_m, src2dst, gateup_input, gateup_input_scale)
```

**`src2dst` 索引的核心逻辑**:

```
deepgemm_compute_src2dst_triton_kernel:

对于排序后的每个位置 dst_id:
  src_id = reorder_ids[dst_id]              # 原始展平位置 (token*topk+k)
  expert_id = topk_ids[src_id]              # 该 token 的专家 ID
  expert_dst_start = seg_indptr[expert_id]  # 该专家在排序序列中的起始位置
  expert_dst_offset = dst_id - expert_dst_start  # 在该专家组内的偏移
  final_dst = expert_id * m_max + expert_dst_offset  # 3D 布局中的位置

  src2dst[src_id] = final_dst               # 记录映射关系
```

### 3.3 DeepGEMM: `pre_permute_deepep_normal_to_deep_gemm` (Contiguous 路径)

DeepEP-Normal 模式使用 `ep_scatter` 将 token 散列到连续布局:

```python
def pre_permute_deepep_normal_to_deep_gemm(dispatch_output, ...):
    (hidden_states, hidden_states_scale, topk_ids, topk_weights,
     num_recv_tokens_per_expert) = dispatch_output

    all_tokens = sum(num_recv_tokens_per_expert)

    # 分配紧凑的 2D 缓冲区 (无填充)
    input_tensor = torch.empty((all_tokens, K), ...)
    input_tensor_scale = torch.empty(...)  # fp8 时
    m_indices = torch.empty(all_tokens, ...)    # 每个 token 的专家 ID
    output_index = torch.empty_like(topk_ids)   # 反向映射索引

    # ep_scatter: 两步 kernel
    ep_scatter(hidden_states, hidden_states_scale, topk_ids,
               num_recv_tokens_per_expert_gpu, expert_start_loc,
               input_tensor, input_tensor_scale, m_indices, output_index, ...)

    # Kernel 1: 计算 expert_start_loc (前缀和) + 填充 m_indices
    # Kernel 2: 对每个 token 的每个 top-k，原子分配位置并拷贝数据

    running_state["output_index"] = output_index  # 保存反向映射

    return DeepGemmRunnerInput(
        hidden_states=input_tensor,      # [all_tokens, K]
        hidden_states_scale=input_tensor_scale,
        use_masked_gemm=False,           # 使用连续布局
        m_indices=m_indices,             # [all_tokens]
    )
```

**`output_index` 索引逻辑**:

```
ep_scatter Kernel 2:
对于每个 token t 和其 top-k 专家 k:
  expert_id = topk_ids[t, k]
  if expert_id >= 0:
    slot = atomic_add(&expert_start_loc[expert_id], 1)  # 原子递增获取位置
    output_index[t, k] = slot       # 记录: token t 的第 k 个专家放在 slot 位置
    input_tensor[slot, :] = hidden_states[t, :]  # 拷贝数据
    m_indices[slot] = expert_id     # 标记该位置的专家 ID
```

### 3.4 Pre-Permute 对比总结

| 特性 | Triton (内嵌在 fused_experts_impl) | DeepGEMM Standard (Masked) | DeepGEMM DeepEP-Normal (Contiguous) |
|------|------|------|------|
| 排序方法 | `moe_align_block_size` (CUDA kernel) | `torch.sort` + 自定义 triton kernel | `ep_scatter` (原子分配) |
| 输出布局 | 原始 hidden_states + 索引数组 | 3D `[E, m_max, K]` | 2D `[all_tokens, K]` |
| 填充粒度 | BLOCK_SIZE_M (32/64/128) | 256 | 无 (紧凑排列) |
| 索引机制 | `sorted_token_ids` + `expert_ids` | `src2dst` | `m_indices` + `output_index` |
| 是否拷贝数据 | **否** (原地引用) | **是** (重排到 3D 缓冲区) | **是** (散列到 2D 缓冲区) |

---

## 4. Runner Core 执行逻辑详解

### 4.1 Triton: `fused_experts_impl`

**完整执行流程**:

```
输入: hidden_states [num_tokens, K], w1 [E, N, K], w2 [E, K', N//2],
      topk_weights [num_tokens, topk], topk_ids [num_tokens, topk]

Step 1: Token 排序对齐
  sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(topk_ids, BLOCK_SIZE_M, E)

Step 2: 分配中间缓冲区
  cache = torch.empty(total_tokens * max(N, K'), ...)     # 共享内存池
  intermediate_cache1 = cache[:total_tokens*N].view(...)   # GEMM1 输出
  intermediate_cache2 = torch.empty(total_tokens, N//2, ...)  # 激活输出
  intermediate_cache3 = cache[:M*topk*K'].view(M, topk, K')   # GEMM2 输出

Step 3: GEMM1 (gate + up projection)
  invoke_fused_moe_kernel(
      A = hidden_states,               # [num_tokens, K]
      B = w1,                           # [E, N, K]
      C = intermediate_cache1,          # [total_padded_tokens, N]
      sorted_token_ids, expert_ids, num_tokens_post_padded,
      mul_routed_weight = apply_router_weight_on_input,
      top_k = topk,
      config = config,                  # BLOCK_SIZE_M/N/K, GROUP_SIZE_M, ...
  )

Step 4: 激活函数
  silu_and_mul(intermediate_cache1.view(-1, N), intermediate_cache2)
  # 或 gelu_and_mul, swiglu_with_alpha_and_limit 等

Step 5: GEMM2 (down projection)
  invoke_fused_moe_kernel(
      A = intermediate_cache2,          # [total_padded_tokens, N//2]
      B = w2,                           # [E, K', N//2]
      C = intermediate_cache3,          # [M, topk, K'] 或直接到 out_hidden_states
      sorted_token_ids, expert_ids, num_tokens_post_padded,
      mul_routed_weight = NOT apply_router_weight_on_input,
      top_k = 1,                        # 注意: 第二次 top_k=1
      config = down_config or config,
      a_use_tma = down_moe_use_tma,     # TMA 描述符支持
      b_use_tma = down_moe_use_tma,
  )

Step 6: Sum-Reduce (topk 加权合并)
  out = routed_scaling_factor * sum(topk_weights * intermediate_cache3, dim=1)
  # 优化路径:
  #   topk=1: 直接写入
  #   topk=2: torch.add
  #   其他: moe_sum_reduce (CUDA) / moe_sum_reduce_triton (HIP)

输出: out_hidden_states [num_tokens, K']
```

#### 4.1.1 Triton Kernel 内部执行逻辑 (`fused_moe_kernel`)

```
Grid 组织:
  total_programs = num_pid_m * num_pid_n
  num_pid_m = ceil(EM / BLOCK_SIZE_M)    # EM = sorted_token_ids.shape[0]
  num_pid_n = ceil(N / BLOCK_SIZE_N)

  # 分组映射 (Super-grouping, 优化 L2 cache 复用)
  group_id = pid // (GROUP_SIZE_M * num_pid_n)
  pid_m = group_id * GROUP_SIZE_M + (pid % group_size_m)
  pid_n = (pid % group_size_in_group) // group_size_m

每个 program (thread block) 执行:

  1. 确定当前 block 的 token 和专家:
     offs_token = sorted_token_ids[pid_m * BLOCK_SIZE_M + local_idx]  # 收集 token 索引
     off_experts = expert_ids[pid_m]                                  # 当前 block 的专家

  2. 计算 A 矩阵的行 (恢复原始 token 位置):
     token_row = offs_token // top_k    # 从展平索引恢复 token 行号
     A 行: hidden_states[token_row, :]

  3. 计算 B 矩阵的行 (选择专家权重):
     B 行: w1[off_experts, :, :]       # 第 off_experts 个专家的权重

  4. 分块矩阵乘法 (K 维度分块):
     accumulator = zeros([BLOCK_SIZE_M, BLOCK_SIZE_N], float32)
     for k_start in range(0, K, BLOCK_SIZE_K):
         a_tile = load(A[token_row, k_start:k_start+BLOCK_SIZE_K])   # [BM, BK]
         b_tile = load(B[off_experts, :, k_start:k_start+BLOCK_SIZE_K])  # [BK, BN]
         accumulator += dot(a_tile, b_tile)

  5. 可选: 乘以路由权重
     if MUL_ROUTED_WEIGHT:
         moe_weight = topk_weights[offs_token]
         accumulator *= moe_weight[:, None]

  6. 写入输出 (带 mask，跳过填充 token):
     store(C[offs_token, :], accumulator, mask=token_mask)
```

**`c_sorted` 模式**: 当 `down_moe_use_tma=True` 时，GEMM1 的输出按 `offs_token_id` (块内顺序索引) 而非 `offs_token` (全局 token 索引) 写入。这样 GEMM2 可以使用 TMA 描述符进行高效加载。

### 4.2 DeepGEMM: `DeepGemmRunnerCore.run`

根据 `use_masked_gemm` 和 `dtype` 分发到 4 条路径:

```
run(runner_input, quant_info, running_state):
  if not use_masked_gemm:
    if bf16: _run_bf16_contiguous_gemm()   # 路径 A
    else:    _run_contiguous_gemm()         # 路径 B (fp8)
  else:
    if bf16: _run_masked_bf16_gemm()        # 路径 C
    else:    _run_masked_gemm()             # 路径 D (fp8)
```

#### 4.2.1 路径 C: `_run_masked_bf16_gemm` (Standard dispatcher + bf16 最常用路径)

```
输入:
  hidden_states: [num_groups, m, K]    # 按专家分组的 3D 输入
  masked_m: [num_groups]               # 每组有效 token 数
  expected_m: int                      # 预期平均 token 数
  w13_weight: [E, N, K]               # gate+up 权重
  w2_weight: [E, N2, N//2]            # down 权重

Step 1: GEMM1 (gate + up projection)
  gateup_output = torch.empty((num_groups, m, N), dtype=bf16)
  deep_gemm_wrapper.grouped_gemm_nt_bf16_masked(
      a = hidden_states,               # [E, m_max, K]   LHS 激活
      b = w13_weight,                  # [E, N, K]       RHS 权重 (NT 布局)
      d = gateup_output,               # [E, m_max, N]   输出
      masked_m = masked_m,             # [E]             有效行数
      expected_m = expected_m,
  )
  # 底层调用: deep_gemm.m_grouped_bf16_gemm_nt_masked
  #   对每个专家 e，计算 a[e, :masked_m[e], :] @ b[e].T → d[e, :masked_m[e], :]
  #   超过 masked_m[e] 的行被 mask 跳过，不参与计算

Step 2: 激活函数 (带 mask)
  down_input = torch.empty((num_groups, m, N//2), dtype=bf16)
  silu_and_mul_masked_fwd(gateup_output, down_input, masked_m)
  # 对每个专家 e，仅处理前 masked_m[e] 个 token
  # gateup_output[e, t, 0:N:2] → gate, [e, t, 1:N:2] → up
  # down_input[e, t, :] = silu(gate) * up

Step 3: GEMM2 (down projection)
  down_output = torch.empty((num_groups, m, N2), dtype=bf16)
  deep_gemm_wrapper.grouped_gemm_nt_bf16_masked(
      a = down_input,                  # [E, m_max, N//2]
      b = w2_weight,                   # [E, N2, N//2]
      d = down_output,                 # [E, m_max, N2]
      masked_m = masked_m,
      expected_m = expected_m,
      overlap_args = ...,              # 可选: 通信-GEMM 重叠
  )

输出: down_output [num_groups, m, N2]
```

#### 4.2.2 路径 A: `_run_bf16_contiguous_gemm` (DeepEP-Normal + bf16)

```
输入:
  hidden_states: [all_tokens, K]       # 连续 2D 输入
  m_indices: [all_tokens]              # 每个 token 的专家 ID

Step 1: GEMM1
  gateup_output = torch.empty((all_tokens, N), dtype=bf16)
  deep_gemm_wrapper.grouped_gemm_nt_bf16_contig(
      a = hidden_states,               # [all_tokens, K]
      b = w13_weight,                  # [E, N, K]
      d = gateup_output,               # [all_tokens, N]
      m_indices = m_indices,           # [all_tokens]  每个 token 的专家
  )
  # 底层调用: deep_gemm.m_grouped_bf16_gemm_nt_contiguous
  #   对每个 token t，计算 a[t, :] @ b[m_indices[t]].T → d[t, :]

Step 2: 激活函数
  down_input = torch.empty((all_tokens, N//2), dtype=bf16)
  silu_and_mul(gateup_output.view(-1, N), down_input)

Step 3: GEMM2
  down_output = torch.empty((all_tokens, K), dtype=bf16)
  deep_gemm_wrapper.grouped_gemm_nt_bf16_contig(
      a = down_input,
      b = w2_weight,
      d = down_output,
      m_indices = m_indices,
  )

输出: down_output [all_tokens, K]
```

### 4.3 Runner Core 关键区别

| 特性 | Triton (`fused_experts_impl`) | DeepGEMM (Masked) | DeepGEMM (Contiguous) |
|------|------|------|------|
| GEMM 调用方式 | `invoke_fused_moe_kernel` (Triton JIT kernel) | `deep_gemm_wrapper.grouped_gemm_nt_*_masked` | `deep_gemm_wrapper.grouped_gemm_nt_*_contig` |
| 分块策略 | BLOCK_SIZE_M/N/K (可配置) | DeepGEMM 内部自动分块 | DeepGEMM 内部自动分块 |
| 空行处理 | 填充 token 在 kernel 内 mask | `masked_m` 参数告知 GEMM 跳过 | 无填充，无需 mask |
| 激活函数 | `silu_and_mul` (全量) | `silu_and_mul_masked_fwd` (带 mask) | `silu_and_mul` (全量) |
| 中间缓冲区 | 共享 `cache` 池 | 逐步分配 | 逐步分配 |
| 路由权重 | GEMM kernel 内乘 (`MUL_ROUTED_WEIGHT`) | post_permute 时乘 | post_permute 时乘 |
| 输出格式 | `[M, topk, K']` 或 `[M, K']` | `[E, m_max, K']` | `[all_tokens, K']` |
| 原地操作 | `inplace=True` 时复用输入 | 否 | 否 |
| 分块处理 | 64K token 一块 | 一次性处理 | 一次性处理 |
| TMA 支持 | GEMM2 可用 TMA 描述符 | DeepGEMM 内部管理 | DeepGEMM 内部管理 |
| GEMM 重叠 | 不支持 | `down_gemm_overlap_args` | 不支持 |

---

## 5. Post-Permute 详解

Post-permute 负责 `RunnerOutput → CombineInput` 的转换，包括将 GEMM 输出从 runner 特定布局转换回 dispatcher 期望的格式，并完成 top-k 加权合并。

### 5.1 Triton: `post_permute_triton_to_standard` (当前为 Dead Code)

Triton 的 fused 路径已在 `fused_experts_impl` 内部完成了 sum-reduce，所以 post_permute 几乎不需要做任何事:

```python
def post_permute_triton_to_standard(runner_output, ...):
    return StandardCombineInput(hidden_states=runner_output.hidden_states)
```

**注意**: 此函数当前是 dead code，因为 Standard + Triton 走 fused 路径。

### 5.2 DeepGEMM Standard: `post_permute_deep_gemm_to_standard`

这是 DeepGEMM 最关键的 post_permute，负责从 3D 分组输出中恢复每个 token 的最终结果:

```python
def post_permute_deep_gemm_to_standard(runner_output, quant_info, runner_config, running_state):
    # runner_output.hidden_states: [E, m_max, hidden_dim]
    # running_state 中保存了: src2dst, topk_ids, topk_weights, 原始形状/类型/设备

    output = torch.empty([num_tokens, hidden_dim], dtype=original_dtype, ...)

    # 使用 triton kernel 进行反向重排 + 加权合并
    post_reorder_triton_kernel[(num_tokens,)](
        runner_output.hidden_states,  # 输入: [E, m_max, hidden_dim]
        output,                       # 输出: [num_tokens, hidden_dim]
        src2dst,                      # 索引: [num_tokens * topk]
        topk_ids,                     # [num_tokens, topk]
        topk_weights,                 # [num_tokens, topk]
        top_k,                        # top-k 值
        hidden_dim,
        BLOCK_SIZE=512,
    )

    if runner_config.routed_scaling_factor is not None:
        output *= runner_config.routed_scaling_factor

    return StandardCombineInput(hidden_states=output)
```

**`post_reorder_triton_kernel` 内部逻辑**:

```
对于每个源 token src_idx (每个 token 启动一个 program):
  对于 hidden_dim 的每个 512 元素块:
    sum_vec = zeros(512)

    对于每个 top-k 索引 idx (0..topk-1):
      expert_id = topk_ids[src_idx * top_k + idx]

      if expert_id > 0:   # 注意: expert_id=0 被视为无效 (identity)
        dst_idx = src2dst[src_idx * top_k + idx]   # 该 token 在 3D 输出中的位置
        weight = topk_weights[src_idx * top_k + idx]

        # 从 3D GEMM 输出中加载
        gemm_out_row = down_output[dst_idx // m_max, dst_idx % m_max, offset:offset+512]
        # 实际内存访问: down_output[dst_idx * hidden_dim + offset]

        sum_vec += gemm_out_row * weight

    output[src_idx * hidden_dim + offset] = sum_vec
```

**关键**: `src2dst` 数组在 pre_permute 中构建，在 post_permute 中反查使用。它建立了 `(token_idx, topk_idx) → 3D_position` 的映射关系。

### 5.3 DeepGEMM DeepEP-Normal: `post_permute_deep_gemm_to_deepep_normal`

```python
def post_permute_deep_gemm_to_deepep_normal(runner_output, quant_info, runner_config, running_state):
    hidden_states = runner_output.hidden_states  # [all_tokens, K] (连续布局)
    topk_ids = running_state["topk_ids"]
    topk_weights = running_state["topk_weights"]
    output_index = running_state["output_index"]  # ep_scatter 时保存的反向索引

    gather_out = torch.empty([num_tokens, hidden_dim], dtype=bf16, ...)
    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)

    return DeepEPNormalCombineInput(hidden_states=gather_out, topk_ids, topk_weights)
```

**`ep_gather` 内部逻辑**:

```
对于每个 token t 和 hidden_dim 的每个 BLOCK_D 块:
  accumulator = 0

  对于每个 top-k 索引 k:
    expert_id = topk_ids[t, k]
    if expert_id >= 0:
      source_token_index = output_index[t, k]   # 从 ep_scatter 保存的位置
      acc_weight = topk_weights[t, k]
      tmp = input_tensor[source_token_index, offset:offset+BLOCK_D]
      accumulator += tmp * acc_weight

  output_tensor[t, offset:offset+BLOCK_D] = accumulator
```

### 5.4 DeepGEMM DeepEP-LL: `post_permute_deep_gemm_to_deepep_ll`

```python
def post_permute_deep_gemm_to_deepep_ll(runner_output, ...):
    return DeepEPLLCombineInput(
        hidden_states=runner_output.hidden_states,   # 直接传递 3D 输出
        topk_ids=running_state["topk_ids"],
        topk_weights=running_state["topk_weights"],
    )
```

DeepEP-LL 的 combine 由 DeepEP 库内部处理，所以只需直接传递。

### 5.5 Post-Permute 对比总结

| 特性 | Triton (Fused 内部) | DeepGEMM Standard | DeepGEMM DeepEP-Normal | DeepGEMM DeepEP-LL |
|------|------|------|------|------|
| 加权合并时机 | GEMM2 之后 (sum-reduce) | post_permute 内 | post_permute 内 | DeepEP 库内部 |
| 反向重排 | 不需要 (GEMM2 输出已按 token 排列) | `src2dst` + `post_reorder_triton_kernel` | `output_index` + `ep_gather` | 不需要 |
| 路由权重乘法 | GEMM kernel 内 或 sum-reduce 时 | post_reorder kernel 内 | ep_gather kernel 内 | DeepEP 内部 |
| 额外 kernel | `moe_sum_reduce` | `post_reorder_triton_kernel` | `ep_gather` | 无 |

---

## 6. 数据流全景对比

### 6.1 Triton (Standard Dispatcher) 完整数据流

```
hidden_states [num_tokens, K]
       │
       │ (1) moe_align_block_size
       ├──→ sorted_token_ids [total_padded], expert_ids [num_blocks], num_tokens_post_padded
       │
       │ (2) GEMM1: invoke_fused_moe_kernel
       │     A = hidden_states,  B = w1 [E,N,K]
       │     kernel 内通过 sorted_token_ids 索引 token
       │     kernel 内通过 expert_ids 选择权重
       │     可选: MUL_ROUTED_WEIGHT
       │
       ├──→ intermediate_cache1 [total_padded, N]
       │
       │ (3) silu_and_mul
       │
       ├──→ intermediate_cache2 [total_padded, N//2]
       │
       │ (4) GEMM2: invoke_fused_moe_kernel
       │     A = intermediate_cache2,  B = w2 [E,K',N//2]
       │     可选: TMA, MUL_ROUTED_WEIGHT (与 GEMM1 互补)
       │
       ├──→ intermediate_cache3 [M, topk, K']
       │
       │ (5) moe_sum_reduce
       │     out = routed_scaling_factor * sum(topk_weights * cache3, dim=1)
       │
       └──→ out_hidden_states [num_tokens, K']
```

### 6.2 DeepGEMM (Standard Dispatcher) 完整数据流

```
hidden_states [num_tokens, K]
       │
       │ (1) pre_permute: moe_ep_deepgemm_preprocess
       │     排序 topk_ids → seg_indptr, masked_m
       │     计算 src2dst [num_tokens * topk]
       │     填充 gateup_input [E, m_max, K]
       │     保存 src2dst, topk_ids, topk_weights 到 running_state
       │
       ├──→ gateup_input [E, m_max, K]
       │
       │ (2) GEMM1: grouped_gemm_nt_bf16_masked
       │     a = gateup_input,  b = w13_weight [E,N,K]
       │     按 masked_m[e] 限制每个专家的有效行
       │
       ├──→ gateup_output [E, m_max, N]
       │
       │ (3) silu_and_mul_masked_fwd (带 mask)
       │
       ├──→ down_input [E, m_max, N//2]
       │
       │ (4) GEMM2: grouped_gemm_nt_bf16_masked
       │     a = down_input,  b = w2_weight [E,N2,N//2]
       │     可选: overlap_args (通信-GEMM 重叠)
       │
       ├──→ down_output [E, m_max, N2]
       │
       │ (5) post_permute: post_reorder_triton_kernel
       │     使用 src2dst 反查 3D 位置
       │     加载 down_output 中对应行
       │     乘以 topk_weights 并累加
       │     可选: *= routed_scaling_factor
       │
       └──→ output [num_tokens, hidden_dim]
```

### 6.3 DeepGEMM (DeepEP-Normal Dispatcher) 完整数据流

```
hidden_states [num_recv_tokens, K]  (来自 DeepEP 通信)
       │
       │ (1) pre_permute: ep_scatter
       │     原子分配每个 token 到连续位置
       │     填充 m_indices [all_tokens]
       │     记录 output_index [num_recv_tokens, topk]
       │
       ├──→ input_tensor [all_tokens, K],  m_indices [all_tokens]
       │
       │ (2) GEMM1: grouped_gemm_nt_bf16_contig
       │     a = input_tensor,  b = w13_weight [E,N,K]
       │     通过 m_indices[token] 选择专家权重
       │
       ├──→ gateup_output [all_tokens, N]
       │
       │ (3) silu_and_mul
       │
       ├──→ down_input [all_tokens, N//2]
       │
       │ (4) GEMM2: grouped_gemm_nt_bf16_contig
       │
       ├──→ down_output [all_tokens, K]
       │
       │ (5) post_permute: ep_gather
       │     使用 output_index 反查位置
       │     加载 down_output，乘以 topk_weights 累加
       │
       └──→ gather_out [num_tokens, K]
```

---

## 7. 关键技术差异深度分析

### 7.1 GEMM 计算模型

**Triton**: "排序-索引" 模型
- Token 保持原始布局，通过索引间接访问
- 每个 kernel program block 处理 `BLOCK_SIZE_M` 个 token，所有 token 属于同一个专家
- 填充 token 在 kernel 内通过 mask 跳过 (不贡献计算)
- 权重通过 `expert_ids[pid_m]` 在 kernel 内选择
- Grid: `num_pid_m * num_pid_n`，分组排序优化 L2 cache

**DeepGEMM Masked**: "分组-掩码" 模型
- Token 按专家预排列到 3D 布局 `[E, m_max, K]`
- GEMM 按 "grouped" 模式执行，每个 group (专家) 独立计算
- `masked_m` 告知 GEMM 每个 group 的有效行数，避免计算 padding
- 底层是 DeepGemm JIT 编译的 CUTLASS-style kernel
- m_max 必须是 256 的倍数 (DeepGEMM block_m 约束)

**DeepGEMM Contiguous**: "连续-映射" 模型
- Token 按专家紧凑排列到 2D 布局 `[all_tokens, K]`
- `m_indices` 标记每个 token 的专家 ID
- GEMM 按连续模式执行，通过 m_indices 路由到正确权重
- 无填充，内存效率最高

### 7.2 路由权重乘法

**Triton**: 两个 GEMM 中的一个在 kernel 内乘以路由权重
- GEMM1: `mul_routed_weight = apply_router_weight_on_input`
- GEMM2: `mul_routed_weight = NOT apply_router_weight_on_input`
- 互斥设计，确保路由权重恰好乘一次
- `apply_router_weight_on_input=False` (默认) → GEMM2 内乘权重

**DeepGEMM**: GEMM kernel 不处理路由权重
- 路由权重在 post_permute 阶段通过 `post_reorder_triton_kernel` / `ep_gather` 乘入
- 这简化了 GEMM kernel，但增加了一个额外的加权合并 kernel

### 7.3 激活函数

**Triton**: `silu_and_mul` (CUDA kernel from sgl_kernel)
- 处理所有 token (包括填充的)
- 填充 token 的结果不影响最终输出 (被 mask)

**DeepGEMM Masked**: `silu_and_mul_masked_fwd`
- 仅处理每个专家的前 `masked_m[e]` 个 token
- 跳过 padding 行，节省计算
- 支持 `scale_ue8m0` 模式的 FP8 融合量化

### 7.4 内存管理

**Triton**:
- 共享 `cache` 缓冲区，GEMM1 和 GEMM2 复用内存
- `intermediate_cache3` 从 cache 切片，避免重复分配
- `inplace=True` 时直接复用输入 `hidden_states` 作为输出
- 分块处理 (64K token/chunk) 控制峰值内存

**DeepGEMM**:
- 每步独立分配中间缓冲区
- 使用 `dispose_tensor()` 及时释放不再需要的中间张量
- 不支持 inplace 操作
- 一次性处理所有 token (无分块)

### 7.5 GEMM 重叠 (Overlap)

**Triton**: 不支持 GEMM-通信重叠

**DeepGEMM Masked**: 支持 `down_gemm_overlap_args`
- 在 GEMM2 开始前记录 `start_event`
- 传递 `overlap_args` 和 `max_block_n` 给 DeepGEMM kernel
- DeepGEMM 内部可以在 GEMM 计算过程中与通信操作重叠
- H20 GPU 上使用更小的 `max_block_n=160`

### 7.6 精度差异的根源

两个 backend 在 bf16 下产生不同结果的核心原因:

1. **累加顺序不同**: Triton kernel 按 `BLOCK_SIZE_K` 分块累加，DeepGEMM 的 grouped GEMM 使用不同的分块策略和累加器管理，导致 bf16 浮点加法的不同舍入路径

2. **MUL_ROUTED_WEIGHT 的位置**: Triton 在 GEMM kernel 内乘以路由权重 (与矩阵乘法结果融合)，DeepGEMM 在 post_permute 时单独乘入。不同的乘法顺序导致不同的舍入

3. **填充行的影响**: Triton 对填充行也计算了 GEMM (结果被 mask 忽略)，这些计算可能影响 GPU 缓存行为和计算调度

**预期精度范围**: 对于 bf16 (epsilon ≈ 7.8e-3)，不同 GEMM 实现的最大相对误差在 `1e-3 ~ 1e-2` 范围内是正常的。如果误差远大于 `1e-2`，则可能存在 bug。

---

## 8. 配置与选择逻辑

### 8.1 Backend 自动选择

```python
# Fp8MoEMethod.create_moe_runner (fp8.py):
if backend == AUTO:
    if ENABLE_JIT_DEEPGEMM and (a2a_backend.is_deepep() or a2a_backend.is_mooncake()):
        backend = DEEP_GEMM
    else:
        backend = TRITON

# UnquantizedFusedMoEMethod.create_moe_runner (unquant.py):
if backend == AUTO:
    if ENABLE_JIT_DEEPGEMM and a2a_backend.is_deepep() and SGLANG_DEEPEP_BF16_DISPATCH:
        backend = DEEP_GEMM
    else:
        backend = TRITON
```

### 8.2 GEMM 路径选择

```
Standard dispatcher (无 EP):
  Triton:  Fused 路径 → fused_experts_impl
  DeepGEMM: Split 路径 → pre_permute_standard → _run_masked_bf16_gemm → post_permute_standard

DeepEP Normal dispatcher:
  DeepGEMM: Split 路径 → pre_permute_deepep_normal → _run_bf16_contiguous_gemm → post_permute_deepep_normal

DeepEP Low-Latency dispatcher:
  DeepGEMM: Split 路径 → pre_permute_deepep_ll → _run_masked_bf16_gemm → post_permute_deepep_ll
```

### 8.3 环境变量控制

| 环境变量 | 作用 | 默认值 |
|---------|------|--------|
| `SGLANG_MOE_RUNNER_BACKEND` | 选择 runner backend | `auto` |
| `SGLANG_MOE_A2A_BACKEND` | 选择 all-to-all backend | `none` |
| `SGLANG_DEEPEP_BF16_DISPATCH` | DeepEP bf16 模式 | `false` |
| `SGLANG_MASKED_GEMM_FAST_ACT` | 融合 SiLU+FP8量化 | `false` |
| `SGLANG_DEEPGEMM_ON_H20` | H20 GPU 优化 | `false` |
| `SGLANG_CI_DISABLE_MOE_FUSED_FUNC` | 禁用 fused 路径 | `false` |
| `SGLANG_USE_AITER` | AMD AITER 库 | `false` |

---

## 附录: 索引映射关系总结

### Triton 的 `sorted_token_ids` 映射

```
sorted_token_ids[i] 的含义:
  - 值 < num_tokens * topk:  指向展平的 (token_idx * topk + topk_idx)
  - 值 = num_tokens * topk:  填充哨兵值

GEMM kernel 内使用:
  token_row = sorted_token_ids[i] // topk    → hidden_states 的行号
  expert_id = expert_ids[i // BLOCK_SIZE_M]  → 权重矩阵索引
```

### DeepGEMM 的 `src2dst` 映射

```
src2dst[i] 的含义 (i = token_idx * topk + topk_idx):
  值 = expert_id * m_max + offset_in_expert

Pre-permute 使用:
  gateup_input[dst_idx // m_max, dst_idx % m_max, :] = hidden_states[token_idx, :]

Post-permute 使用:
  down_output[dst_idx // m_max, dst_idx % m_max, :] → 加权合并到 output[token_idx, :]
```

### DeepGEMM 的 `output_index` 映射 (Contiguous 路径)

```
output_index[t, k] 的含义:
  token t 的第 k 个 top-k 专家在连续缓冲区中的位置

Pre-permute (ep_scatter) 使用:
  input_tensor[output_index[t, k], :] = hidden_states[t, :]

Post-permute (ep_gather) 使用:
  down_output[output_index[t, k], :] → 加权合并到 gather_out[t, :]
```
