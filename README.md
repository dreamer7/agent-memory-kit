# agent-memory-kit

**[English](README.md)** · [Русская версия](README.ru.md)

**Production hardening for mem0-style agent long-term memory.** One year of real
use on a personal AI assistant taught us that out-of-the-box memory pipelines
quietly rot: auto-collection fills up with conversational noise, the extractor
LLLM gets billed once per chat turn, vector stores silently drop keyword search,
and nobody dedups anything. This kit is the ops layer that fixes all of it —
measured on a live system, not a demo.

**Nothing here touches your data.** No conversations, no collections, no keys are
published — only code, units, patches and the numbers that justify them.

## What it does

| Component | What it fixes | Measured effect |
|---|---|---|
| `episodes/` — periodic episodic extraction | a cron job reads raw chat turns (watermark, resume-safe), asks an LLM for 0–3 factual episodes, PII-redacts them, stores in a separate episodes store | replaced "LLM rewrites the whole transcript every compression" with clean episode memory |
| `patches/hermes-mem0-batching.patch` | batch sync: buffer N turns, one extractor call per batch | **6× fewer extractor LLM calls**, better cross-turn fact context |
| `hygiene/` — noise & duplicate cleaners | regex noise classifier + dedup (first-80-chars key) over the auto-collection | **368 of 1628 points deleted (22.6%)**: 246 noise + 143 duplicates; auto-episode streams were 62% duplicates before dedup |
| `embed/` — resident OpenAI-compatible embedding service | keeps the embedder hot in RAM behind `/v1/embeddings`; systemd `MemoryMax` cap | kills the 3 s cold-load on every search/add round-trip |
| `infra/` | Qdrant as a systemd-managed Docker service + backup script | crash-safe, restartable, backed up |
| `scripts/mem0_patch_guard.sh` | upstream updates (`plugins install mem0`) silently wipe local patches | auto-restore from snapshot + ALERT on merge conflicts |

## Latency: seconds → milliseconds

The November audit of the live pipeline (details in `docs/latency.md`): embed
round-trip **3.13 s → 0.04–0.22 s** (resident embed server), Qdrant filtered
search **2.04 s → 0.12 s** (persistent client), search moved off the critical
path via prefetch — user-visible retrieval cost went from ~3 s to ~0.
Rule of thumb: anything with a model load or client handshake inside the request
path is a bug, not a knob.

## Battle results that shaped the design

We ran frozen-needle battles over real conversation windows (harness ships with
`context-gate/bench/`):

- **Extraction needs a strong model.** Cloud flash-class model: 8/8 verbatim
  identifiers (paths, IPs, versions, IDs). Local 1.7B–9B (Q4…BF16): 0/8 —
  they either paraphrase identifiers away or ignore the output format entirely
  (39-line format violation in one run). So: extractor stays on the cheap cloud
  model (~₽0.1/1K tokens, ~10K tokens/day for a busy assistant), recall goes
  through embeddings locally.
- **Auto-collected memory without hygiene rots fast**: 16% noise records,
  62% duplicate episodes in one quarter of continuous use.

## Quickstart

```bash
# 1. vector store
cd infra && docker compose up -d qdrant        # + qdrant-mem0.service wrapper

# 2. resident embedder
sudo cp infra/mem0-embed.service /etc/systemd/system/
pip install -r embed/requirements-embed.txt
sudo systemctl enable --now mem0-embed

# 3. episodic extraction (cron) + hygiene (cron)
python episodes/auto_episode_job.py            # BOX_BASE/DB via env
python hygiene/cleanup_auto.py --dry-run

# 4. Hermes users only: batching patch + guard
patch -p0 < patches/hermes-mem0-batching.patch
cron: */30 * * * * scripts/mem0_patch_guard.sh
```

## Layout

```
episodes/   auto_episode_job.py, episodic.py (search-chain, PII redactor, watermarks)
hygiene/    cleanup_auto.py (noise+dupes), cleanup_dupes.py, backup_qdrant.sh
embed/      embed_server.py (stdlib+fastembed, OpenAI-compatible), pinned deps
patches/    hermes-mem0-batching.patch (6-turn sync batching for the Hermes mem0 plugin)
infra/      docker-compose.yml (Qdrant), systemd units
scripts/    mem0_patch_guard.sh (patch survival across upstream updates)
docs/       pitfalls.md — 12 lessons, each one cost real debugging time;
          latency.md (3 s → 0.2 s audit), hybrid-and-dedup.md (retrieval + dedup design), embeddings.md (384→768 migration); every doc has a `.ru.md` twin
```

## What this is not

- not a memory framework — it hardens **mem0 + Qdrant + an agent runtime** you
  already run;
- the Hermes plugin patch is Hermes-specific (MIT upstream); everything else is
  runtime-agnostic;
- battle harness lives in the sibling repo [`context-gate`](https://github.com/dreamer7/context-gate) `bench/`.

## License

MIT. Embedding model: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (768-d, Apache-2.0) — see `docs/embeddings.md` for why we picked it.
