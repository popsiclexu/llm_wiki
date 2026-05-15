# Deterministic Inference 实现逻辑精简梳理

## 总体目标

`--enable-deterministic-inference` 用于降低动态 batching、prefix/radix cache、attention split、采样随机性、MoE kernel 路径等因素引入的非确定性，使相同输入在相同配置下尽量得到一致输出。

核心思路：

1. 固定采样路径和采样 seed。
2. 启用 batch-invariant CUDA ops。
3. 限制并调整 attention backend。
4. 固定 attention split 策略。
5. 避免部分非确定性 MoE / DeepSeek 优化路径。

---

## 1. 参数入口

### 默认值

`python/sglang/srt/server_args.py`

```python
enable_deterministic_inference: bool = False
```

默认关闭。

### CLI flag

```bash
--enable-deterministic-inference
```

开启后：

```python
enable_deterministic_inference = True
```

### 隐式开启

当设置 `rl_on_policy_target` 时，会强制开启 deterministic inference：

```python
self.enable_deterministic_inference = True
os.environ["SGLANG_ENABLE_DETERMINISTIC_INFERENCE"] = "1"
```

---

## 2. ServerArgs 层面的全局变化

开启后会设置：

```python
SGLANG_ENABLE_DETERMINISTIC_INFERENCE=1
```

并触发以下行为。

### 2.1 强制 sampling backend

```python
self.sampling_backend = "pytorch"
```

关闭时使用用户配置或默认 sampling backend。

### 2.2 限制 attention backend

deterministic inference 只支持：

```python
["flashinfer", "fa3", "triton"]
```

如果用户显式指定其他 backend，会直接报错。

### 2.3 自动选择 attention backend

如果用户没有指定 backend，开启 deterministic 后按如下规则选择：

| 条件 | backend |
|---|---|
| Blackwell/更新架构 + DeepSeek-like 模型 | `triton` |
| Blackwell/更新架构 + 非 DeepSeek 模型 | `flashinfer` |
| 其他 GPU 架构 | `fa3` |

### 2.4 DeepSeek-like 模型限制

DeepSeek-like 模型开启 deterministic 后只允许：

```python
["fa3", "triton"]
```

不允许 `flashinfer`。

### 2.5 radix cache 处理

支持 deterministic radix cache 的 backend 只有：

```python
["fa3", "triton"]
```

因此：

| backend | deterministic 下 radix cache |
|---|---|
| `fa3` | 支持 |
| `triton` | 支持 |
| `flashinfer` | 强制禁用 |

### 2.6 TP > 1 通信路径变化

开启 deterministic 且 `tp_size > 1` 时：

```python
os.environ["NCCL_ALGO"] = "allreduce:tree"
self.disable_custom_all_reduce = True
```

---

## 3. Scheduler 分支变化

`Scheduler.init_deterministic_inference_config()` 中：

关闭 deterministic：

```python
self.truncation_align_size = None
```

开启 deterministic 后：

| backend | truncation align size |
|---|---|
| `flashinfer` | `SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE`，默认 `4096` |
| `triton` | `SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE`，默认 `4096` |
| `fa3` | `None` |

---

## 4. Batch-invariant ops

`ModelRunner` 初始化时，如果开启 deterministic：

```python
enable_batch_invariant_mode()
```

会替换 CUDA 上的部分 PyTorch op：

| 原 op | deterministic 下实现 |
|---|---|
| `aten::mm` | `mm_batch_invariant` |
| `aten::addmm` | `addmm_batch_invariant` |
| `aten::_log_softmax` | `_log_softmax_batch_invariant` |
| `aten::mean.dim` | `mean_batch_invariant` |
| `aten::bmm` | `bmm_batch_invariant` |
| `torch.bmm` | monkeypatch 为 `bmm_batch_invariant` |

关闭时不替换，走 PyTorch 原始实现。

---

## 5. Sampling 分支变化

### 5.1 SamplingBatchInfo

开启 deterministic 后，每个 batch 会携带 request 级别的 `sampling_seed`：

```python
sampling_seed = torch.tensor(
    [r.sampling_params.sampling_seed for r in reqs],
    dtype=torch.int32,
    device=device,
)
```

关闭时：

```python
sampling_seed = None
```

默认 seed：

```python
sampling_seed = 42
```

### 5.2 Sampler

开启后走 seed-based multinomial：

```python
multinomial_with_seed(probs, sampling_seed, positions)
```

关闭时走：

```python
torch.multinomial(probs, num_samples=1)
```

---

## 6. Attention backend 分支变化

## 6.1 FlashInfer

开启 deterministic 后：

```python
self.decode_use_tensor_cores = True
self.prefill_split_tile_size = 4096
self.decode_split_tile_size = 2048
self.disable_cuda_graph_kv_split = True
```

并设置 FlashInfer workspace 为 `2048 MiB`。

主要变化：

| 场景 | 开启后 | 关闭时 |
|---|---|---|
| prefill/extend | `use_ragged=False` | 普通场景可 `use_ragged=True` |
| prefill split | 固定 split size，默认 `4096` | `None` / heuristic |
| decode split | 固定 split size，默认 `2048` | `None` / heuristic |
| CUDA graph decode | 禁用 split kv | 不禁用 |

注意：FlashInfer deterministic 下会强制关闭 radix cache。

---

## 6.2 Triton attention

开启 deterministic 后：

```python
self.split_tile_size = 256
self.static_kv_splits = False
```

其中 `split_tile_size` 可由环境变量配置：

```bash
SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE
```

KV split 计算变成固定 tile size：

```python
num_kv_splits = ceil(seq_len / split_tile_size)
```

extend attention 也会改走 unified 1-stage kernel：

```python
_forward_extend_unified(...)
```

关闭时使用原来的 static/dynamic split 和 2-stage extend kernel。

---

## 6.3 FA3 / FlashAttention

开启 deterministic 后：

```python
self.num_splits = 1
```

关闭时：

```python
self.num_splits = 0
```

`0` 表示让 backend heuristic 自动决定 split 数。

---

## 6.4 NSA backend

同 FA3：

```python
self.num_splits = 1  # deterministic 开启
self.num_splits = 0  # deterministic 关闭
```

---

## 7. MoE 分支变化

### 7.1 fused MoE config

开启 deterministic 后，不再使用 optimized MoE kernel config：

```python
return None
```

部分路径会返回固定配置：

```python
{
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
}
```

关闭时根据 dtype、batch、expert、fp8 等条件选择性能优化配置。

### 7.2 MoE router

正常情况下，大 batch 或 expert 数较多时可能走 tensorcore router：

```python
fused_moe_router_tensorcore(...)
```

但 deterministic 开启后该分支被禁用，继续走单 kernel 路径，避免非确定行为。

---

## 8. DeepSeek V2/V3 特殊分支

文件：

```text
python/sglang/srt/models/deepseek_v2.py
```

### 8.1 FA3 attention

开启 deterministic：

```python
_dispatch_mla_subtype(attn, forward_batch)
```

关闭时：

```python
_handle_attention_backend(attn, forward_batch, "fa3")
```

### 8.2 Triton attention

开启 deterministic 后也直接走：

```python
_dispatch_mla_subtype(attn, forward_batch)
```

关闭时根据 forward mode、prefix 情况继续选择 MHA 或其他路径。

### 8.3 Router linear

开启 deterministic 后直接走：

```python
F.linear(hidden_states, self.weight, None)
```

关闭时可能走 prefill CP 或 optimized router GEMM 路径。

---

## 9. 分支变化总表

| 模块 | 开启 deterministic 后 | 关闭/默认 |
|---|---|---|
| ServerArgs | `sampling_backend="pytorch"` | 保持用户/默认 backend |
| ServerArgs | backend 限制为 `flashinfer/fa3/triton` | 无 deterministic 限制 |
| ServerArgs | DeepSeek-like 只允许 `fa3/triton` | 无此限制 |
| ServerArgs | `flashinfer` 强制关闭 radix cache | radix cache 正常逻辑 |
| ServerArgs | TP>1 设置 `NCCL_ALGO=allreduce:tree`，禁用 custom all reduce | 不处理 |
| Scheduler | flashinfer/triton 设置 truncation align size | `None` |
| ModelRunner | 调用 `enable_batch_invariant_mode()` | 不调用 |
| Batch invariant ops | 替换 `mm/addmm/bmm/log_softmax/mean` | PyTorch 原 op |
| Sampling | 创建 `sampling_seed` tensor | `sampling_seed=None` |
| Sampler | `multinomial_with_seed` | `torch.multinomial` |
| FlashInfer | fixed split tile，禁用 ragged，CUDA graph 禁 split kv | 默认/heuristic |
| Triton attention | fixed split tile，extend 走 unified 1-stage | dynamic/static split，2-stage |
| FA3 | `num_splits=1` | `num_splits=0` heuristic |
| NSA | `num_splits=1` | `num_splits=0` heuristic |
| MoE config | 默认/固定 config | optimized config |
| MoE router | 避免 tensorcore router | 大 batch/多 expert 可走 tensorcore |
| DeepSeek attention | 走 MLA dispatch | backend 常规 handler |
| DeepSeek router linear | 直接 `F.linear` | 可能走 optimized GEMM |

---

## 10. 通过现有单测验证 deterministic inference

当前仓库已有 deterministic inference 相关单测，主要分为 **CI 入口** 和 **HTTP 测试工具** 两层。

### 10.1 主要测试文件

| 文件 | 作用 |
|---|---|
| `test/srt/test_deterministic.py` | CI 单测入口，覆盖 `flashinfer` / `fa3` / `triton` 三种 backend |
| `python/sglang/test/test_deterministic_utils.py` | 公共测试基类，负责启动 server 并执行测试 |
| `python/sglang/test/test_deterministic.py` | 实际 HTTP 测试工具，包含 `single` / `prefix` / `radix_cache` / `p_vs_d` 模式 |
| `test/nightly/test_deepseek_v3_deterministic.py` | DeepSeek V3 nightly，覆盖 `fa3` / `triton` |
| `test/nightly/test_qwen3_next_deterministic.py` | Qwen3-Next MoE nightly，覆盖 TP=4 场景 |

---

### 10.2 标准 CI 单测入口

`test/srt/test_deterministic.py` 中定义了三个测试类：

```python
TestFlashinferDeterministic
TestFa3Deterministic
TestTritonDeterministic
```

分别使用：

```bash
--attention-backend flashinfer
--attention-backend fa3
--attention-backend triton
```

公共 server 参数来自 `COMMON_SERVER_ARGS`：

```python
COMMON_SERVER_ARGS = [
    "--trust-remote-code",
    "--cuda-graph-max-bs",
    "32",
    "--enable-deterministic-inference",
]
```

默认模型：

```python
Qwen/Qwen3-8B
```

因此标准单测会验证：

- deterministic inference 是否能正常启动；
- 三种 attention backend 是否都能工作；
- CUDA graph 场景下输出是否稳定；
- 不同 batch size / prefix 组合下输出是否一致。

运行示例：

```bash
python3 -m unittest test.srt.test_deterministic.TestFlashinferDeterministic
python3 -m unittest test.srt.test_deterministic.TestFa3Deterministic
python3 -m unittest test.srt.test_deterministic.TestTritonDeterministic
```

也可以在 `test/srt` 目录下运行：

```bash
python3 -m unittest test_deterministic.TestFlashinferDeterministic
python3 -m unittest test_deterministic.TestFa3Deterministic
python3 -m unittest test_deterministic.TestTritonDeterministic
```

---

### 10.3 `test_single`：验证不同 batch size 下输出一致

位置：

```text
python/sglang/test/test_deterministic_utils.py
```

测试逻辑：

```python
args.test_mode = "single"
args.n_trials = 20
results = test_deterministic(args)
```

对应实现：

```python
for i in range(1, args.n_trials + 1):
    batch_size = i
    text = send_single(args, prompt=[PROMPT_1] * batch_size)
    texts.append(text)

return [len(set(texts))]
```

设计意图：

- 用同一个 prompt；
- batch size 从 `1` 到 `20` 变化；
- 每轮 batch 内都是同一个 prompt；
- 比较每轮返回文本是否完全一致。

通过标准：

```python
len(set(texts)) == 1
```

即同一个 prompt 在不同 batch size 下只能有一种输出。

注意：当前代码中 `args.temperature = 0.5` 写在 `test_deterministic(args)` 之后，所以 `test_single` 实际测的是默认 `temperature=0.0` 的 greedy 场景。

---

### 10.4 `test_prefix_with_logprobs`：验证 shared prefix + logprobs 一致

位置：

```text
python/sglang/test/test_deterministic_utils.py
```

测试逻辑：

```python
args.test_mode = "prefix"
args.n_start = 10
args.n_trials = 10
args.temperature = 0.5
args.return_logprob = True
results = test_deterministic(args)
```

对应实现会构造 4 个不同长度的 shared-prefix prompt：

```python
len_prefix = [1, 511, 2048, 4097]
prompts = [LONG_PROMPT[: len_prefix[i]] for i in range(4)]
```

然后 batch size 从 `10` 到 `19` 变化，每轮随机从这 4 个 prompt 中采样组成 batch。

验证内容：

1. 同一个 prefix prompt 在不同 batch size / batch composition 下输出文本一致；
2. 开启 `return_logprob=True` 后，输出 token logprobs 也严格一致。

logprobs 比较逻辑：

```python
if lp1[1] != lp2[1]:
    return False

if abs(lp1[0] - lp2[0]) > 0:
    return False
```

也就是要求：

- token id 完全一致；
- logprob float 完全一致。

通过标准：

```python
每个 prefix prompt 的 unique output 数量都等于 1
所有 output_token_logprobs 完全一致
```

---

### 10.5 `radix_cache` 模式：验证 cached prefill 与 uncached prefill 一致

位置：

```text
python/sglang/test/test_deterministic.py
```

运行方式：

```bash
python3 -m sglang.test.test_deterministic --test-mode radix_cache
```

测试步骤：

1. warmup；
2. flush cache；
3. 用随机 token ids 做一次生成；
4. 构造 `initial_token_ids + first_output_token_ids[:-1]`；
5. 在有 radix cache 的情况下生成 1 个 token；
6. flush cache；
7. 在无 cache 的情况下用相同 prefix 再生成 1 个 token；
8. 比较 cached prefill 和 uncached prefill 的 token id / logprob。

核心判断：

```python
token_match = cached_token_id == uncached_token_id
logprob_match = cached_logprob == uncached_logprob
```

通过标准：

```python
cached prefill == uncached prefill
```

注意：该测试明确认为 `decode` 和 `prefill` kernel 的结果可以不同；真正要求一致的是 cached prefill 与 uncached prefill。

---

### 10.6 `p_vs_d` 模式：验证生成 logprobs 与 replay/input logprobs 一致

位置：

```text
python/sglang/test/test_deterministic.py
```

运行方式：

```bash
python3 -m sglang.test.test_deterministic --test-mode p_vs_d
```

设计意图偏 RL 场景：

1. 先对一批 prompts 做生成，拿到完整的 `input + output token ids` 和 logprobs；
2. flush cache；
3. 把第一次得到的完整 token ids 作为第二次请求的输入；
4. 比较第一次生成阶段的 token/logprobs 和第二次 prefill/input 阶段的 token/logprobs。

核心比较：

```python
TokenIdsAndLogprobs.compare(info_a_item["io"], info_b_item["input"])
```

通过标准：

- token ids 完全一致；
- logprobs 完全一致。

这个模式可以验证 rollout 阶段和 replay / training 阶段的 logprob consistency。

---

### 10.7 Nightly 覆盖

#### DeepSeek V3

文件：

```text
test/nightly/test_deepseek_v3_deterministic.py
```

模型：

```python
lmsys/sglang-ci-dsv3-test
```

覆盖 backend：

```python
fa3
triton
```

对应实现限制：DeepSeek-like 模型 deterministic 下只允许 `fa3` / `triton`。

#### Qwen3-Next MoE

文件：

```text
test/nightly/test_qwen3_next_deterministic.py
```

模型：

```python
Qwen/Qwen3-Next-80B-A3B-Instruct
```

覆盖：

```python
flashinfer + tp=4
triton + tp=4
```

主要验证：

- MoE 模型 deterministic 路径；
- TP > 1 场景；
- NCCL tree allreduce / custom allreduce 禁用后的稳定性；
- MoE router / MoE kernel config 的 deterministic 分支。

---

### 10.8 推荐验证顺序

如果只想快速验证该 feature，建议按以下顺序：

1. 跑标准 backend 单测：

```bash
python3 -m unittest test.srt.test_deterministic.TestFa3Deterministic
python3 -m unittest test.srt.test_deterministic.TestTritonDeterministic
python3 -m unittest test.srt.test_deterministic.TestFlashinferDeterministic
```

2. 手动跑 radix cache 模式，仅适用于 `fa3` / `triton`：

```bash
python3 -m sglang.test.test_deterministic --test-mode radix_cache
```

3. 手动跑 `p_vs_d` 模式验证 RL logprob consistency：

```bash
python3 -m sglang.test.test_deterministic --test-mode p_vs_d --n-trials 20
```

4. 如果有多卡和 MoE 模型，再跑 nightly：

```bash
python3 -m unittest test.nightly.test_qwen3_next_deterministic.TestTritonDeterministic
python3 -m unittest test.nightly.test_deepseek_v3_deterministic.TestTritonDeterministic
```

---

### 10.9 当前单测覆盖和注意点

| 测试 | 覆盖点 |
|---|---|
| `test_single` | 同 prompt，不同 batch size，文本一致 |
| `test_prefix_with_logprobs` | shared prefix，不同 batch size，文本 + logprobs 一致 |
| `radix_cache` | cached prefill vs uncached prefill 一致 |
| `p_vs_d` | generation logprobs vs replay/input logprobs 一致 |
| DeepSeek nightly | DeepSeek-like + `fa3` / `triton` |
| Qwen3-Next nightly | MoE + TP=4 |

注意点：

1. `test_single` 当前 `temperature=0.5` 设置在测试执行之后，因此实际测的是 greedy 场景。
2. `COMMON_SERVER_ARGS` 在多个测试类里被原地 `extend`，理论上存在测试类之间参数污染风险；更安全的写法是使用 `COMMON_SERVER_ARGS.copy()`。

---

## 11. 一句话总结

`--enable-deterministic-inference` 本质上是通过固定采样、固定 attention split、替换 batch-invariant CUDA ops、约束 backend、绕开部分非确定性优化 kernel，来减少 dynamic batching 和 GPU reduction 顺序变化导致的推理结果差异。
