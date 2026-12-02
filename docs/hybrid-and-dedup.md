# Hybrid retrieval & the dedup story

[Русская версия](hybrid-and-dedup.ru.md)
The two design decisions people most often rebuild wrong. Code lives in
`episodes/episodic.py` (retrieval) and `hygiene/` + `episodes/auto_episode_job.py` (dedup);
this is the rationale.

## Hybrid: dense + an exact-token BM25 slot

Dense embeddings are great at "that thing about the router" and terrible at
`henet2`, `qrest.py`, `10.2026`, `1.3.4` — rare identifiers with no semantic mass.
Our search chain therefore runs **hop 0.5 = BM25 over exact tokens** (tokenizer:
latin + cyrillic + digits + underscore/hyphen, lowercased) in parallel with the
vector hop, and BM25-exclusive hits go straight into the merge — dense would
never surface them.

Implementation notes:
- BM25 is computed honestly over the **whole collection** (exact corpus
  statistics) in-process. At 1–3k episodes that costs milliseconds; this is the
  regime where that's fine.
- At scale, move BM25 into Qdrant sparse vectors — the schema slot
  (`sparse: bm25 w/ idf`) is structurally ready; our numbers say the
  in-process version stays fine well past the typical personal-agent corpus.
- Separate trap: the **mem0 library's own** BM25/keyword path silently disables
  itself when `fastembed` is missing in the runtime venv (pitfall #1). That is
  *their* BM25; it is not this one, and one being healthy says nothing about the other.

## Dedup: two layers, cosine is not enough

**Where the duplicates come from:** mem0's ADD-form extraction re-extracts the
same fact every turn it appears in, with tiny wording drift. One quarter of
continuous use → 143 near-dupes in the fact collection, and 62% of auto-generated
episodes were duplicates of episodes that already existed.

**Write-time layer** (`auto_episode_job.py`): before storing an episode, compare
its token set against episodes from the last 7 days; containment ≥ 0.8 → skip.
Cheap, stdlib REST, stops the flood at the source.

**Batch layer** (`cleanup_auto.py`): periodic sweep of the auto-collection —
normalized first-80-char key for exact near-dupes, plus token-set containment
≥ 0.85 for drifted paraphrases, run dry-first, then delete. First run on a
quarter-old collection: 1628 → 1260 points (246 noise, 143 dupes).

Why not embedding-cosine for dedup? Measured on our data: true near-dupes
("X installed v2" vs "installed X to v2 across turns") sit at cosine 0.95+
*and* unrelated facts sometimes do too; token containment is discriminative where
cosine is not. Use embeddings to *find*, tokens to *compare*.
