# Embeddings: why 768-d multilingual replaced 384-d English

[Русская версия](embeddings.ru.md)
## The wrong model we started with

The first pipeline used `BAAI/bge-small-en-v1.5` — 384-d, **English-only**.
Our memory is a Russian/English mix: Russian facts got embedded through an
English tokenizer's approximation, retrieval quality was mushy, and cosine
thresholds were basically noise-calibrated.

## The move (2026-10-18)

`BAAI/bge-small-en-v1.5` (384d) → `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
(768d, Apache-2.0). Note: the 768 dimensions are a *consequence* of choosing a
multilingual model, not the point — the point is language coverage. If your
memory is single-language, a strong 384-d model is cheaper and just as good.

Migration recipe (`migrate_768.py`, kept in `episodes/`): scroll every collection,
recreate with `size=768`, re-index **with the same point IDs** (payloads untouched),
then — and this is the part everyone forgets — **retune similarity thresholds**.
Cosine scores are model-specific: thresholds calibrated on bge (where 0.5 was
"match") were meaningless on mpnet. We retuned to 0.35 across search, dedup and
extraction gates, then verified: noise queries return 0 hits, real queries hit
correct facts, search stayed 0.02 s.

## Costs and side notes

- storage: 2× vector bytes (768×4 B vs 384×4 B ≈ 3 KB/point) — irrelevant at
  personal/agent scale; embed cost ~2× but it's resident and warm (~20–150 ms/round-trip);
- the embedder model load (~3.8 s) is exactly why the resident service exists
  (`embed/`) — and why its cache must live on disk, not `/tmp` tmpfs;
- if you migrate later: do not mix vectors from two models in one collection.
  Recreate-and-reindex atomically per collection, keep the old snapshot (see
  `hygiene/backup_qdrant.sh`) until the new one is verified.

## Verification log from our migration

116 points across 4 collections re-indexed; 56 junk points from the pre-migration
pipeline purged in the same pass; post-move spot checks: noise → 0 results,
real queries → correct facts, search 0.02 s.
