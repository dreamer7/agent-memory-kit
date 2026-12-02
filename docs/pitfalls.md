# Pitfalls (each cost a debugging session)

[Русская версия](pitfalls.ru.md)
1. **mem0 silently disables BM25** when `fastembed` is missing in the runtime venv —
   the "BM25 keyword search disabled" warning buries in startup logs. Keyword recall
   quietly drops; re-check after every dependency/environment change.
2. **spaCy warnings** (`mem0ai[nlp]` model not installed) are printed on every start
   and mean server-side fact inference is degraded. Either install the extras or
   accept the difference consciously.
3. **Default per-turn sync = one extractor LLM call per chat turn.** For a busy
   assistant this is 10× the cost and each call sees only ~900 chars of context.
   Batch 6+ turns per call (`patches/hermes-mem0-batching.patch`) — cheaper and better facts.
4. **Message truncation kills extraction.** Syncing per message cut at sentence
   boundaries (~450 chars) produced fragments like "давай до утра оставим" with no
   context. Send turn *pairs* or window-level chunks instead.
5. **Auto-collected memory without hygiene**: 16% conversational noise ("asked",
   "reminded", "sent an image") + 62% duplicate episodes after one quarter.
   Dedup key = first 80 normalized chars; noise = regex on Russian chat verbs
   (see `hygiene/cleanup_auto.py`). Run it from cron, not ad hoc.
6. **Qdrant scroll pagination key is `next_page_offset`** (not `next_page`) — and a
   non-paginated scroll *silently* returns only the first page. Collection stats and
   audits must page until exhaustion or you undercount by design.
7. **Watermark pattern for cron extractors**: store last-processed timestamp in a
   file, process only newer rows, write the watermark *after* successful LLM call.
   Interrupted runs then retry safely; without this, jobs both skip and duplicate windows.
8. **Episode window budget by characters, not messages**: ~9000 chars of transcript
   ≈ one extraction call that neither truncates mid-sentence nor wastes tokens.
9. **PII redactor on the output side.** Episodes get stored — regex out home city,
   names, contacts *before* they enter the collection, not after. (Yes, this file
   itself was sanitized before publishing.)
10. **Cap the embedder's RSS** (`MemoryMax`): FastEmbed leaks ~100 MB on model reload
    loops; an uncapped resident service eventually eats the box.
11. **Upstream plugin updates wipe local patches.** Keep `.orig` + patched snapshots,
    run a guard from cron that restores the snapshot and ALERTS if the upstream file
    changed meaningfully — otherwise batching silently reverts to per-turn tomorrow.
12. **Distinguish "memory search slow" from "embedder cold".** If search pays model
    load on every call, make the embedder a resident service (this kit) — tuning
    Qdrant/ANN params will not fix a 3 s cold start.
