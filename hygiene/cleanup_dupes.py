"""
Cleanup — удаление дублей фактов из hermes_memory_optimized.

Проблема: два писателя использовали разные ID точек.
  - core.py      : детерминированный SHA-256 id (true upsert) ✅
  - api/fact_extractor.py : uuid.uuid4() — каждый вызов создавал новую точку ❌
Результат: один и тот же факт хранился многократно.

Логика:
  1. Скроллим все точки коллекции.
  2. Группируем по нормализованному content (без учёта регистра/лишнего пробела).
  3. В группе из N одинаковых фактов оставляем тот, который лучше всего
     рангируется при запросе своим же текстом (максимальная self-similarity),
     остальные удаляем.
"""

import re
from mem_system.core import MemoryManager, COLLECTION_NAME


def normalize(text: str) -> str:
    """Нормализуем content для сравнения дублей."""
    t = text.strip().lower()
    # Убираем префикс 'passage: ', который иногда попадает в payload.
    if t.startswith("passage: "):
        t = t[len("passage: "):]
    t = re.sub(r"\s+", " ", t)
    return t


def best_point(points, mgr: MemoryManager):
    """Возвращает точку с максимальной self-similarity (лучшая репрезентация группы)."""
    best_id = None
    best_score = -1.0
    for p in points:
        content = (p.payload.get("content") if hasattr(p, "payload") else "") or ""
        q = normalize(content)
        try:
            res = mgr.client.query_points(
                collection_name=COLLECTION_NAME,
                query=[v for _, v in mgr.model.embed([q])],
                limit=1,
            )
            pts = getattr(res, "points", None) or []
            sc = pts[0].score if pts else 0.0
        except Exception:
            sc = 0.0
        if sc > best_score:
            best_score = sc
            best_id = p.id
    return best_id


def main():
    mgr = MemoryManager()
    coll = COLLECTION_NAME
    print(f"Коллекция: {coll}")

    # 1. Скроллим все точки
    all_points = []
    next_offset = None
    while True:
        scroll, next_offset = mgr.client.scroll(
            collection_name=coll,
            limit=500,
            with_payload=True,
            offset=next_offset,
        )
        all_points.extend(scroll)
        if not next_offset:
            break

    print(f"Всего точек до очистки: {len(all_points)}")

    # 2. Группируем по нормализованному content
    groups = {}
    for p in all_points:
        key = normalize((p.payload.get("content") if hasattr(p, "payload") else "") or "")
        if not key:
            continue
        groups.setdefault(key, []).append(p)

    unique_keys = len(groups)
    print(f"Уникальных фактов (по content): {unique_keys}")

    # 3. В каждой группе оставляем лучший, остальные удаляем
    to_delete = []
    for key, pts in groups.items():
        if len(pts) <= 1:
            continue
        keep = best_point(pts, mgr)
        for p in pts:
            if p.id != keep:
                to_delete.append(p.id)

    print(f"К удалению (дубли): {len(to_delete)}")

    if to_delete:
        mgr.client.delete(collection_name=coll, points_selector=to_delete)
        print("Дубли удалены.")
    else:
        print("Нечего удалять — дублей нет.")

    # Итог
    final = []
    off = None
    while True:
        scroll, off = mgr.client.scroll(
            collection_name=coll, limit=500, with_payload=True, offset=off
        )
        final.extend(scroll)
        if not off:
            break
    print(f"ИТОГ: {len(final)} точек (было {len(all_points)})")


if __name__ == "__main__":
    main()
