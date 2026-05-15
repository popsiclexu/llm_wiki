---
title: SGLang KV Cache Scheduling
category: concepts
tags: [domain/software-engineering, domain/infrastructure, type/concept]
sources: [_raw/sglang-kv-cache-and-scheduling.md]
summary: 该页面梳理 SGLang 在 KV cache 受限时的调度策略：入口校验、prefill 估算、decode retract 与 abort 的联动机制。
provenance:
  extracted: 0.8
  inferred: 0.15
  ambiguous: 0.05
created: 2026-04-17T09:48:46Z
updated: 2026-04-17T09:48:46Z
---

# SGLang KV Cache Scheduling

该机制描述了请求从进入调度器到 decode 执行期间，如何在有限 KV cache 下尽量维持请求推进。

## Key Ideas

- 请求校验阶段重点是 `input_tokens + max_new_tokens` 不超过模型上下文长度；并不直接按总 KV cache 容量拦截请求。
- `PrefillAdder.add_one_req()` 对普通请求将 `max_new_tokens` 截断到 4096 后估算总 token 预算，空间不足时返回 `NO_TOKEN` 并留在等待队列。
- decode 阶段若 `check_decode_mem()` 失败，系统会通过 `retract_decode` 回收占用较高请求的 cache，并将请求放回等待队列。
- 被 retract 的请求保留已生成 `output_ids`，后续重调度会带着这些输出继续推进。
- 当仅剩最后请求且仍无法满足 decode 内存需求时，请求会被 `FINISH_ABORT` 终止并上报错误。

## Linked Concepts

- [[concepts/sglang-ignore-eos-retract-loop]]
- [[entities/sglang]]
- [[references/sglang-kv-cache-and-scheduling-note]]

## Open Questions

- `new_token_ratio` 在不同负载模式下的默认值调整策略是否有公开说明？^[ambiguous]
- 何种工作负载最容易触发“持续 retract 但不 finish”的病态循环？^[inferred]
