---
title: ignore_eos Retract Loop in SGLang
category: concepts
tags: [domain/software-engineering, domain/infrastructure, type/concept]
sources: [_raw/sglang-kv-cache-and-scheduling.md]
summary: 当 ignore_eos 与超长 max_new_tokens 叠加时，请求可能因不响应 EOS 而在 KV cache 压力下反复 retract，出现长时间无完成输出。
provenance:
  extracted: 0.78
  inferred: 0.17
  ambiguous: 0.05
created: 2026-04-17T09:48:46Z
updated: 2026-04-17T09:48:46Z
---

# ignore_eos Retract Loop in SGLang

该模式关注 `ignore_eos=True` 对停止条件与内存压力行为的影响。

## Mechanism

- token 停止检查中，`ignore_eos=True` 会直接跳过 EOS 结束条件，生成不会因 EOS 自动停止。
- 该分支在 prefill 中走 `add_one_req_ignore_eos`，不做 4096 clip，且通过更保守方式预留 token 空间。
- 在 `max_new_tokens` 很大且 KV cache 较小场景下，请求可能持续触发 decode 内存不足，进入 retract→回队→重调度循环。
- 来源给出的典型案例显示：普通请求可能因 EOS 提前完成，而 `ignore_eos` 请求可能长期不 finish 并最终超时或 abort。^[inferred]

## Implications

- 长输出与 `ignore_eos` 的组合应与缓存规模联动配置，否则服务可观测到“无输出但持续占用调度资源”的现象。
- 该行为更像调度层资源竞争问题，不是单纯请求入队校验缺失。^[inferred]

## Related

- [[concepts/sglang-kv-cache-scheduling]]
- [[entities/sglang]]
- [[references/sglang-kv-cache-and-scheduling-note]]
