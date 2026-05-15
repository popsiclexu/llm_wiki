---
title: SGLang
category: entities
tags: [domain/ai-ml, domain/software-engineering, type/entity]
sources: [_raw/sglang-kv-cache-and-scheduling.md]
summary: SGLang 在这份笔记中被呈现为一个推理服务系统，其调度器通过 prefill 估算、decode retract 与 abort 机制在有限 KV cache 下维持吞吐。
provenance:
  extracted: 0.7
  inferred: 0.25
  ambiguous: 0.05
created: 2026-04-17T09:48:46Z
updated: 2026-04-17T09:48:46Z
---

# SGLang

SGLang 在该来源中以服务端调度实现为中心出现，重点是请求长度校验、KV cache 压力下的调度与中止路径。^[inferred]

## Key Ideas

- 请求入口主要约束 `context_len` 与 `max_req_len`，而不是在入队时做总 KV cache 容量硬校验。
- prefill 阶段对普通请求采用乐观估计（`max_new_tokens` clip 到 4096）以减少过度保守拒绝。
- 当 `ignore_eos=True` 时，调度分支会更保守预留空间并跳过 EOS 停止，导致长输出请求更容易触发 retract 循环。
- decode 阶段在显存/缓存不足时会 retract 长输出请求并回队重排，极端情况下触发 abort。

## Related

- [[concepts/sglang-kv-cache-scheduling]]
- [[concepts/sglang-ignore-eos-retract-loop]]
- [[references/sglang-kv-cache-and-scheduling-note]]
