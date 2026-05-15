---
title: SGLang KV Cache 与请求调度机制（笔记）
category: references
tags: [domain/software-engineering, domain/ai-ml, type/reference]
sources: [_raw/sglang-kv-cache-and-scheduling.md]
summary: 对原始草稿的结构化归档，覆盖请求校验、prefill 估算、ignore_eos 行为、decode retract/abort 以及关键源码位置索引。
provenance:
  extracted: 0.9
  inferred: 0.08
  ambiguous: 0.02
created: 2026-04-17T09:48:46Z
updated: 2026-04-17T09:48:46Z
---

# SGLang KV Cache 与请求调度机制（笔记）

该页保存原始草稿的核心证据点，作为概念页的可追溯来源。

## Coverage

- 请求入口校验：强调 context 长度限制与 `max_req_len` 约束。
- prefill 行为：普通请求使用 clip 估算，`ignore_eos` 分支改走保守路径。
- decode 行为：内存不足时执行 retract，必要时对最后请求 abort。
- 典型场景：`max_new_tokens=32768` 且 cache=20K 时，`ignore_eos` 请求可能长期不完成。
- 关键源码索引：`tokenizer_manager.py`、`scheduler.py`、`schedule_policy.py`、`schedule_batch.py`、`tp_worker.py`。

## Related Pages

- [[concepts/sglang-kv-cache-scheduling]]
- [[concepts/sglang-ignore-eos-retract-loop]]
- [[entities/sglang]]
