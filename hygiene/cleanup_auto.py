#!/usr/bin/env python3
"""A2 maintenance (2026-12-02): clean hermes_mem0_auto of extraction noise and near-dupes.

- noise: lines matching the "проинформирован/спросил/напомнил..." chatter patterns the
  mem0 OSS extractor still produces despite custom_instructions.
- near-dupes: identical facts re-extracted across turns; normalized first-80-chars key,
  keep the EARLIEST point, delete the rest.
Run manually or weekly via cron. --dry-run only reports.
"""
import json
import re
import sys
import urllib.request

QDRANT = "http://localhost:6333"
COLL = "hermes_mem0_auto"

NOISE_RE = re.compile(
    r"проинформир|спросил|уточн|напомн|получил напомин|попросил|сообщил, что|"
    r"интересовался|отправил (изображение|картинку|фото|ссылку)|был осведомлён|"
    r"хочет проверить|ждёт|ожидает завершения|запустил процесс proc_|выразил",
    re.I,
)
WORD_RE = re.compile(r"[а-яa-z0-9]{4,}", re.I)


def rest(path, body=None, method=None):
    req = urllib.request.Request(
        QDRANT + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
        method=method or ("POST" if body is not None else "GET"),
    )
    return json.load(urllib.request.urlopen(req, timeout=30))


def scroll_all():
    pts, off = [], None
    while True:
        b = {"limit": 256, "with_payload": True}
        if off:
            b["offset"] = off
        r = rest(f"/collections/{COLL}/points/scroll", b)["result"]
        pts.extend(r["points"])
        off = r.get("next_page_offset")
        if not off:
            break
    return pts


def main():
    dry = "--dry-run" in sys.argv
    pts = scroll_all()
    total = len(pts)

    def text(p):
        return str((p.get("payload") or {}).get("data", ""))

    noise = [p for p in pts if NOISE_RE.search(text(p))]

    # near-dupes: strong containment on token sets, not just prefix equality
    kept_keys = []  # (token_set, point_id)
    dupes = []
    for p in sorted(pts, key=lambda x: (x.get("payload") or {}).get("created_at") or ""):
        toks = set(w.lower() for w in WORD_RE.findall(text(p))[:40])
        if len(toks) < 5:
            continue
        hit = None
        for kt, kid in kept_keys:
            inter = len(toks & kt)
            if inter and inter / min(len(toks), len(kt)) >= 0.85:
                hit = kid
                break
        if hit:
            dupes.append(p["id"])
        else:
            kept_keys.append((toks, p["id"]))

    kill = {p["id"] for p in noise} | set(dupes)
    print(f"{COLL}: total={total} noise={len(noise)} dupes={len(dupes)} to_delete={len(kill)} dry={dry}")
    if dry or not kill:
        return
    ids = list(kill)
    for i in range(0, len(ids), 256):
        rest(f"/collections/{COLL}/points/delete", {"points": ids[i:i+256]})
    after = rest(f"/collections/{COLL}")["result"]["points_count"]
    print(f"deleted {len(ids)}, points_count now {after}")


if __name__ == "__main__":
    main()
