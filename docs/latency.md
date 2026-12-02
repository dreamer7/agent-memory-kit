# Latency: seconds → milliseconds

[Русская версия](latency.ru.md)
Measured during the November audit of a live mem0 pipeline (personal assistant,
~2k messages/day). The search path felt "3 seconds slow"; the culprit was never
the vector search itself — it was everything *around* it.

| Stage | Before | After | Fix |
|---|---|---|---|
| Embedding round-trip | **3.13 s** first call (model loaded per call) | **0.04–0.22 s** | resident embed server (`embed/`), model loaded once, OpenAI-compatible endpoint |
| Qdrant filtered search | **2.04 s** (client re-init per call) | **0.12 s** | persistent client / SDK-compatible drop-in, no per-call handshake |
| Search injected into the agent turn | blocks the reply (~3 s user-visible) | ~0 s user-visible | prefetch thread: search runs in parallel with turn generation, injected before tool phase |
| Extraction (write path) | synchronous, blocks turn | 0 user-visible | background sync worker + 6-turn batching |
| Cold-start traps | FastEmbed cache on full disk; re-download on reboot | one-time | relocated cache dir, pinned model files, `Restart=always` unit |

Two rules came out of it:

1. **Anything with model load or client handshake inside the request path is a
   latency bug, not a latency knob.** No ANN tuning fixes a 3 s cold embed; a
   resident service does.
2. **Read path parallel, write path background.** Retrieval that blocks the
   answer should overlap generation; extraction that follows the answer should
   never be inline at all.

Warm-path budget after the audit: embed (0.2 s) + Qdrant (0.1 s) + rerank/parse
(< 0.1 s) ≈ **sub-0.5 s** end-to-end for a memory search, off the critical path.
