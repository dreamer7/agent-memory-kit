#!/usr/bin/env python3
"""auto_episode_job.py — автозапись эпизодов из истории Hermes (cron, почасово).

Цикл: читает новые сообщения user/assistant из state.db после watermark-метки,
РЕЖЕТ ИХ НА ЧАНКИ ≤9000 симв (B1, 02.12: раньше хвост обрезался и начало окна
терялось молча), каждый чанк прогоняет через LLM (облако alice-flash, боксовая
gemma — fallback), пишет 0–3 эпизода на чанк в hermes_episodes.
B2 (02.12): перед записью дедуп с эпизодами за 7 дней и внутри прогона
(совпадение токен-множеств ≥0.8 → пропуск) — ручные эпизоды не дублируются.
Гарантии: spool в episodic.add_episode; watermark двигается после каждого
успешно обработанного чанка.
"""
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, "/root")
from mem_system.episodic import EpisodicMemory  # noqa: E402

STATE_DB = "/root/.hermes/state.db"
MEM0_JSON = "/root/.hermes/mem0.json"
WATERMARK = "/root/mem_system/state/ep_watermark"
MAX_CHARS_CHUNK = 9000
OVERLAP_MSGS = 1          # хвост предыдущего чанка, повторяемый в следующем для связности
DEDUP_WINDOW_S = 7 * 86400
DEDUP_THRESHOLD = 0.8
WORD_RE = re.compile(r"[а-яa-z0-9]{4,}", re.I)
QDRANT_SCROLL = "http://localhost:6333/collections/hermes_episodes/points/scroll"
BOX_BASE = os.environ.get("BOX_BASE", "http://127.0.0.1:8080/v1")
BOX_MODEL = "/opt/models-extra/gemma-4-E4B-it-Q4_K_M.gguf"
MAX_MSG_CHARS = 400
MAX_EPISODES_PER_CHUNK = 3
SKIP_PREFIXES = (
    "[Cron delivery", "[OUT-OF-BAND", "[Context from the interrupted",
    "[The user sent an image", "[SYSTEM", "<system",
    "Gateway message origin",
)


def read_watermark():
    try:
        return float(open(WATERMARK).read().strip())
    except Exception:
        return time.time() - 3600


def write_watermark(ts):
    os.makedirs(os.path.dirname(WATERMARK), exist_ok=True)
    open(WATERMARK, "w").write(str(ts))


def fetch_messages(since):
    con = sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT timestamp, role, content FROM messages "
        "WHERE role IN ('user','assistant') AND timestamp > ? "
        "AND content IS NOT NULL AND content != '' "
        "ORDER BY timestamp ASC",
        (since,),
    ).fetchall()
    con.close()
    out = []
    for ts, role, content in rows:
        c = content.strip()
        if not c or c.startswith(SKIP_PREFIXES):
            continue
        # tool-вызовы ассистента без текста — пропускаем
        if role == "assistant" and len(c) < 20:
            continue
        out.append((ts, role, c[:MAX_MSG_CHARS]))
    return out


def chunk_messages(msgs):
    """B1: sequential chunks ≤ MAX_CHARS_CHUNK with a small tail overlap. Ничего не выбрасывается."""
    chunks, cur, cur_len, carry = [], [], 0, []
    for m in msgs:
        cost = len(m[1]) + len(m[2]) + 3
        if cur and cur_len + cost > MAX_CHARS_CHUNK:
            chunks.append(cur)
            cur = carry[:]           # overlap: последний(е) сообщение(е) следующего окна
            cur_len = sum(len(m[1]) + len(m[2]) + 3 for m in cur)
        cur.append(m)
        cur_len += cost
        carry = cur[-OVERLAP_MSGS:]
    if cur:
        chunks.append(cur)
    return chunks


def transcript_of(msgs):
    return "\n".join(f"{r}: {c}" for _, r, c in msgs)


def call_llm(cfg, transcript):
    llm = cfg["oss"]["llm"]["config"]
    body = {
        "model": llm["model"],
        "temperature": 0.2,
        "max_tokens": 1200,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Ты пишешь эпизоды оперативной памяти ИИ-ассистента. "
                    "Из транскрипта переписки выдели от 0 до 3 эпизодов: "
                    "что конкретно делали, решали, чинили, устанавливали — со всеми "
                    "именами, путями, цифрами и версиями из текста. "
                    "Формат: каждый эпизод — одна строка plain text на русском, "
                    "без маркеров, нумерации и пояснений. "
                    "Не пиши эпизоды про саму переписку ('обсудили', 'рассказал') — "
                    "только про действия и решения. "
                    "Если ничего значимого не было — выведи ровно NONE."
                ),
            },
            {"role": "user", "content": transcript},
        ],
    }
    # ВРЕМЕННО (пока бокс под тестами B25/combat): сначала облако, бокс — fallback.
    # По окончании тестов вернуть порядок: бокс первым, облако fallback.
    body["model"] = llm["model"]
    try:
        return _chat(llm_base(cfg) + "/chat/completions", body, llm["api_key"], 120)
    except Exception:
        body["model"] = BOX_MODEL
        return _chat(BOX_BASE + "/chat/completions", body, "", 300)


def _chat(url, body, key, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data["choices"][0]["message"]["content"].strip()


def llm_base(cfg):
    return cfg["oss"]["llm"]["config"].get("openai_base_url", "https://ai.api.cloud.yandex.net/v1")


def toks_of(text):
    return set(w.lower() for w in WORD_RE.findall(text)[:60])


def recent_episode_tokensets():
    """B2: токен-множества эпизодов за DEDUP_WINDOW_S из Qdrant (REST, stdlib)."""
    cutoff = time.time() - DEDUP_WINDOW_S
    sets, off = [], None
    try:
        while True:
            body = {"limit": 256, "with_payload": True}
            if off:
                body["offset"] = off
            req = urllib.request.Request(
                QDRANT_SCROLL, data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=15))["result"]
            for p in r["points"]:
                pl = p.get("payload") or {}
                if (pl.get("ts_epoch") or 0) >= cutoff:
                    t = toks_of(str(pl.get("content", "")))
                    if len(t) >= 5:
                        sets.append(t)
            off = r.get("next_page_offset")
            if not off:
                break
    except Exception as e:
        print(f"[auto-ep] WARN дедup-скролл: {e}")
    return sets


def is_dupe(line, existing):
    t = toks_of(line)
    if len(t) < 5:
        return False
    for e in existing:
        inter = len(t & e)
        if inter and inter / min(len(t), len(e)) >= DEDUP_THRESHOLD:
            return True
    return False


def main():
    cfg = json.load(open(MEM0_JSON))
    since = read_watermark()
    msgs = fetch_messages(since)
    if not msgs:
        print(f"[auto-ep] нет новых сообщений после {datetime.fromtimestamp(since, tz=timezone.utc):%H:%M}")
        return
    chunks = chunk_messages(msgs)
    print(f"[auto-ep] {len(msgs)} сообщений → {len(chunks)} чанк(ов)")
    ep = EpisodicMemory()
    existing = recent_episode_tokensets()
    added = skipped = 0
    for i, ch in enumerate(chunks):
        answer = call_llm(cfg, transcript_of(ch))
        lines = [
            re.sub(r"^[\s\-•*\d.)]+", "", l).strip()
            for l in answer.splitlines()
            if l.strip() and l.strip().upper() != "NONE"
        ]
        lines = [l for l in lines if len(l) > 20][:MAX_EPISODES_PER_CHUNK]
        for l in lines:
            if is_dupe(l, existing):
                skipped += 1
                print(f"[auto-ep] dupe-skip: {l[:80]}")
                continue
            try:
                ep.add_episode(l, tags=["auto"])
                existing.append(toks_of(l))
                added += 1
                print(f"[auto-ep] + {l[:90]}")
            except Exception as e:  # noqa: BLE01
                print(f"[auto-ep] ERROR add: {e}")
        # чанк обработан — двигаем watermark, следующий чанк не потеряется при крахе
        write_watermark(max(ts for ts, _, _ in ch))
    print(f"[auto-ep] итог: +{added}, dupe-skip {skipped}")


if __name__ == "__main__":
    main()
