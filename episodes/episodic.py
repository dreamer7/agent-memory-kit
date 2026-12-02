"""
episodic.py — эпизодическая память + граф знаний (варианты 2, 3, 4).

Расширяет core.py для «бесконечного контекста»:

1. ЭПИЗОДИЧЕСКАЯ ПАМЯТЬ (variant 2)
   add_episode(text, tags=[]) — записать, что мы делали/решали/сломали.
   load_episodes(limit=N) — вернуть последние эпизоды.
   Архивация: старые эпизоды сжимаются в summary (не теряются).

2. ГРАФ ЗНАНИЙ (variant 3)
   add_entity(name, kind) — создать узел (ты, проект, IP, сервис).
   link(a, b, relation) — связать узлы.
   search_by_entities(names) — найти факты через связи, а не по одному факту.

3. ДНЕВНИК ПРОЕКТА (variant 4)
   log_to_project(text) — дописать в /root/mem_system/project_log.md
   load_project_tail(n_lines) — прочитать последние строки как контекст.

Все данные живут в Qdrant (коллекция hermes_episodes), project_log.md — на диске.
"""

import os
import sys
import json
import math
import time
import hashlib
from datetime import datetime, timezone
from typing import List, Dict, Optional, Set

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mem_system.core import MemoryManager
try:
    from mem_system.qrest import VectorParams, Distance, Filter, FieldCondition, MatchValue
except ImportError:
    from qrest import VectorParams, Distance, Filter, FieldCondition, MatchValue


# --- Настройки ---
EPISODES_COLLECTION = "hermes_episodes"
ENTITY_COLLECTION = "hermes_entities"  # граф: узлы + связи как точки
PROJECT_LOG_PATH = os.environ.get("PROJECT_LOG", "project_log.md")

# Порог для эпизодов — чуть ниже, чем у фактов (эпизоды менее «точны»)
EPISODE_THRESHOLD = float(os.getenv("EPISODE_THRESHOLD", "0.65"))

# Окно «недавних» эпизодов в recency-first поиске (фаза 1).
# Эпизоды моложе этого возраста ищутся в первую очередь — свежие решения
# приоритетны, устаревшие не мешают при продвижении в теме.
RECENT_DAYS = int(os.getenv("EPISODE_RECENT_DAYS", "7"))


class EpisodicMemory:
    """Эпизодическая память + граф знаний на базе того же Qdrant."""

    def __init__(self):
        self.core = MemoryManager()  # переиспользуем движок core.py
        self._ensure_collections()

    def _ensure_collections(self):
        """Создаёт коллекции, если их нет (безопасно при повторе)."""
        resp = self.core.client.get_collections()
        names = [c.name for c in resp.collections]  # версия клиента: .collections
        if EPISODES_COLLECTION not in names:
            self.core.client.create_collection(
                collection_name=EPISODES_COLLECTION,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
            print(f"[episodic] created collection {EPISODES_COLLECTION}")
        if ENTITY_COLLECTION not in names:
            self.core.client.create_collection(
                collection_name=ENTITY_COLLECTION,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
            print(f"[episodic] created collection {ENTITY_COLLECTION}")

    # ------------------------------------------------------------------
    # 1. ЭПИЗОДИЧЕСКАЯ ПАМЯТЬ
    # ------------------------------------------------------------------
    def add_episode(self, text: str, tags: List[str] = None, _spool: bool = True) -> int:
        """Записать эпизод (что мы делали/решали/сломали).

        ГАРАНТИЯ ЗАПИСИ (20.11.2026): после upsert точка вычитывается обратно из
        Qdrant — без подтверждения бросаем RuntimeError; при недоступности
        Qdrant/эмбеддингов эпизод кладется в spool (queue/episodes_spool.jsonl),
        который сливается при следующем запуске. Тише воды, чем молчаливый ноль.
        """
        if not text or not text.strip():
            return 0
        tags = tags or []
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%d %H:%M UTC")
        ts_epoch = int(now.timestamp())  # для recency-first range-фильтрации в Qdrant
        record = f"[{ts}] {text.strip()}"

        # Дедупликация по хэшу (как в core.py)
        ep_hash = hashlib.sha256(record.encode("utf-8")).hexdigest()[:16]

        payload = {
            "content": text.strip(),
            "type": "episode",
            "tags": tags,
            "ts": ts,
            "ts_epoch": ts_epoch,  # числовое поле для range-фильтрации (recency-first)
            "hash": ep_hash,
        }
        # Храним чистый текст (без timestamp) в content — лучше ищется.
        payload["content"] = text.strip()

        try:
            emb = self.core.embed_texts([f"passage: {text.strip()}"])[0]
            ep_id = int.from_bytes(
                hashlib.sha256(record.encode("utf-8")).digest()[:8], "big"
            )
            try:
                from mem_system.qrest import PointStruct
            except ImportError:
                from qrest import PointStruct
            self.core.client.upsert(
                collection_name=EPISODES_COLLECTION,
                points=[PointStruct(id=ep_id, vector=emb, payload=payload)],
            )
            # read-back верификация: точка обязана быть видима сразу (wait=true)
            got = self.core.client.retrieve(collection_name=EPISODES_COLLECTION, ids=[ep_id])
            if not got:
                raise RuntimeError(f"VERIFICATION FAILED: эпизод id={ep_id} не виден в Qdrant после upsert")
            print(f"[episodic] episode ADDED+VERIFIED id={ep_id} ({len(tags)} tags)")
            return ep_id
        except Exception as e:
            if _spool:
                try:
                    self._spool_episode(text, tags)
                    print(f"[episodic] ERROR add_episode: {e} -> SPOOLED (будет дописан при следующем flush)")
                except Exception as e2:
                    print(f"[episodic] ERROR add_episode: {e}; spool тоже лег ({e2})")
            raise

    # --- spool: гарантия, что эпизод не теряется при недоступном Qdrant/эмбеддингах ---
    SPOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "queue", "episodes_spool.jsonl")

    def _spool_episode(self, text: str, tags: Optional[List[str]]):
        os.makedirs(os.path.dirname(self.SPOOL), exist_ok=True)
        with open(self.SPOOL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"text": text.strip(), "tags": tags or []},
                               ensure_ascii=False) + "\n")

    def flush_spool(self) -> int:
        """Слить spool в Qdrant. Возвращает число дозаписанных эпизодов."""
        if not os.path.exists(self.SPOOL):
            return 0
        lines = [l for l in open(self.SPOOL, encoding="utf-8").read().splitlines() if l.strip()]
        if not lines:
            return 0
        os.replace(self.SPOOL, self.SPOOL + ".proc")
        n, rest = 0, []
        for ln in lines:
            try:
                d = json.loads(ln)
                self.add_episode(d["text"], d.get("tags") or None, _spool=False)
                n += 1
            except Exception:
                rest.append(ln)
        if rest:
            with open(self.SPOOL, "w", encoding="utf-8") as f:
                f.write("\n".join(rest) + "\n")
        else:
            try:
                os.remove(self.SPOOL + ".proc")
            except OSError:
                pass
        if n:
            print(f"[episodic] spool flushed: {n} episode(s)")
        return n

    def load_episodes(self, query: str = "", limit: int = 8) -> List[Dict]:
        """Двухфазный recency-first поиск эпизодов.

        Фаза 1 (недавние): семантический поиск только в окне последних RECENT_DAYS
            дней через range-фильтр Qdrant по ts_epoch — свежие решения поднимаются
            наверх, устаревшие не мешают.
        Фаза 2 (все): если релеантных мало — добираем по всей коллекции.

        Это даёт прирост КАЧЕСТВА: когда мы продвигаемся в теме, старые эпизоды
        могут содержать устаревшую информацию, поэтому недавние приоритетны.
        При малом объёме базы разницы в скорости нет (оба пути sub-ms).
        """
        try:
            # --- Фаза 1: недавние эпизоды (range-фильтр по времени) ---
            recent = self._search_episodes(
                query, limit=limit * 2, max_age_days=RECENT_DAYS
            )
            if len(recent) >= min(limit, max(1, limit)):
                return recent[:limit]

            # --- Фаза 2: все эпизоды (добираем, если недостаточно недавних) ---
            all_eps = self._search_episodes(query, limit=limit * 3, max_age_days=None)
            # Дедупликация: не дублируем эпизоды из фазы 1.
            seen = {e["content"] for e in recent}
            merged = list(recent)
            for e in all_eps:
                if e["content"] not in seen:
                    merged.append(e)
                    seen.add(e["content"])
            # Новые первые (по ts_epoch, затем по score).
            merged.sort(key=lambda r: (r.get("_ts_epoch", 0), r.get("score", 0)),
                        reverse=True)
            for e in merged:
                e.pop("_ts_epoch", None)
            return merged[:limit]
        except Exception as e:
            print(f"[episodic] ERROR load_episodes: {e}")
            return []

    # ------------------------------------------------------------------
    # Цепочечный (ассоциативный) поиск: hop1 прямой, hop2 — граф + переформула
    # по ключевым словам из low-confidence попаданий. Каждый хоп ~0.1 с.
    # ------------------------------------------------------------------
    _STOPWORDS = frozenset("""что когда где почему какой какая какие этот этот эта эти как для все был была были есть будет надо нужно сейчас потом тогда потом наша наш наши можно нельзя проект система работает работал работала вопрос задача помнишь помню напомни""".split())

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Токены для BM25: латиница/кириллица/цифры/подчёркивания, в нижний регистр.
        'qrest.py' -> ['qrest','py'], 'iq3_s' -> ['iq3_s']."""
        return re.findall(r"[a-z0-9_а-яё]+", (text or "").lower())

    def _bm25_hits(self, query: str, limit: int, min_score: float = 1.0):
        """Честный BM25 по всей коллекции эпизодов (corpus-статистика точная).

        При ~сотнях точек это 10 мс и точнее, чем sparse-векторы от FastEmbed,
        который считает IDF по батчу (при точечном upsert одной точки статистика
        деградирует). Qdrant-нативный sparse имеет смысл от ~100K точек.
        """
        q_tokens = [t for t in self._tokenize(query)
                    if len(t) >= 3 and t not in self._STOPWORDS]
        if not q_tokens:
            return []
        pts = self.core.client.scroll(
            collection_name=EPISODES_COLLECTION, limit=10000, with_payload=True)
        if isinstance(pts, tuple):
            pts = pts[0] if pts else []
        docs = []
        for p in pts:
            toks = self._tokenize((p.payload or {}).get("content", ""))
            if toks:
                docs.append((p, toks))
        if not docs:
            return []
        N = len(docs)
        avgdl = sum(len(d[1]) for d in docs) / N
        df: Dict[str, int] = {}
        for _, toks in docs:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        k1, b = 1.5, 0.75
        scored = []
        for p, toks in docs:
            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            dl = len(toks)
            for t in q_tokens:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
            if s >= min_score:
                scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        out = []
        for s, p in scored[:limit]:
            out.append({
                "content": (p.payload or {}).get("content", ""),
                "tags": (p.payload or {}).get("tags", []),
                "ts": (p.payload or {}).get("ts", "?"),
                "score": round(s, 2),
                "_bm25": round(s, 2),
                "_id": p.id,
                "_ts_epoch": (p.payload or {}).get("ts_epoch") or 0,
                "_via": "bm25",
            })
        return out

    def _touch_hits(self, results: List[Dict]):
        """Кривая забывания: затронутые поиском эпизоды «омолаживаются» —
        last_access_ts + access_count. Сортировка использует
        max(ts_epoch, last_access_ts), поэтому повторные обращения удерживают
        эпизод в свежем окне, а не тронутые — честно забываются."""
        touched = [r for r in results[:4] if r.get("_id") is not None]
        if not touched:
            return
        now = int(time.time())
        for r in touched:
            try:
                cnt = int(r.get("_access_count", 0) or 0) + 1
                self.core.client.set_payload(
                    collection_name=EPISODES_COLLECTION,
                    payload={"last_access_ts": now, "access_count": cnt},
                    points=[r["_id"]],
                )
            except Exception:
                pass  # touch не критичен для выдачи


    def _salient_terms(self, texts: List[str], exclude_query: str, max_terms: int = 4) -> List[str]:
        """Самые «говорящие» слова из результатов, которых нет в исходном запросе."""
        q_low = (exclude_query or "").lower()
        counts: Dict[str, float] = {}
        for t in texts:
            for w in re.findall(r"[а-яёa-z]{5,}", (t or "").lower()):
                if w in self._STOPWORDS or w in q_low:
                    continue
                counts[w] = counts.get(w, 0) + 1
        # сначала уникальные для одного кандидата (редкие, «говорящие»), затем частотные
        ranked = sorted(counts.items(),
                        key=lambda kv: (0 if kv[1] == 1 else 1, -len(kv[0])))
        return [w for w, _ in ranked[:max_terms]]

    def search_chain(self, query: str, limit: int = 6) -> List[Dict]:
        """Ассоциативная цепочка поиска эпизодов.

        Hop 1: обычный двухфазный recency-first поиск.
        Hop 2a: граф сущностей (search_by_entities) по сущностям из запроса.
        Hop 2b: если hop1 дал мало — low-confidence кандидаты (score 0.40..порог),
              из них извлекаются ключевые слова и делается переформулированный
              запрос по всей коллекции.
        Мерж, дедуп, сортировка (свежесть, затем score). Возвращает не более limit.
        """
        hop1 = self.load_episodes(query, limit=limit)
        merged: Dict[str, Dict] = {e["content"]: e for e in hop1}

        # Hop 0.5: BM25 по точным токенам (qrest.py, iq3_s, IP, номера) — то,
        # что dense-эмбеддинг mpnet системно промахивает (замер A/B 10.11).
        bm25 = self._bm25_hits(query, limit)
        for e in bm25:  # bm25-эксклюзивные попадания (dense их не видит) — в мерж
            if e["content"] not in merged:
                merged[e["content"]] = e

        # Hop 2a: граф (один прыжок: сущности запроса -> связанные эпизоды).
        ents = _extract_entities(query)
        if ents:
            for f in self.search_by_entities(ents, limit=4):
                c = f.get("content", "")
                if c and c not in merged:
                    merged[c] = {"content": c, "tags": f.get("tags", []),
                                 "ts": "?", "score": 0.5, "_ts_epoch": 0,
                                 "_via": "graph"}

        # Hop 2b: переформула по ключевым словам, если прямого попадания мало.
        if len(hop1) < max(2, limit // 2):
            cands = self._search_episodes(query, limit=6, max_age_days=None,
                                          min_score=0.40)
            terms = self._salient_terms([c["content"] for c in cands[:3]], query)
            if terms:
                q2 = f"{query} {' '.join(terms)}"
                for e in self._search_episodes(q2, limit=limit * 2, max_age_days=None,
                                               min_score=0.50):
                    c = e["content"]
                    if c not in merged:
                        e["_via"] = f"requery:{','.join(terms)}"
                        merged[c] = e
        out = list(merged.values())
        # RRF-подобная склейка: кто найден и dense, и BM25 — поднимается;
        # сильный точный BM25-_hit (>=4) идёт над чистой свежестью, остальные
        # остаются в привычном recency-first порядке (он откалиброван A/B).
        dense_rank = {e["content"]: i for i, e in enumerate(hop1)}
        bm25_rank = {e["content"]: i for i, e in enumerate(bm25)}
        def _key(r):
            c = r["content"]
            both = (c in dense_rank) and (c in bm25_rank)
            strong = bm25_rank.get(c, 99) < limit and r.get("_bm25", 0) >= 4.0
            tier = 1 if (both or strong) else 0
            return (tier, r.get("_ts_epoch", 0), r.get("score", 0))
        out.sort(key=_key, reverse=True)
        out = out[:limit]
        self._touch_hits(out)
        return out

    def _search_episodes(self, query: str, limit: int, max_age_days=None,
                         min_score=None):
        """Семантический поиск эпизодов с опциональным range-фильтром по времени.

        max_age_days=None → искать во всей коллекции; число → только эпизоды моложе
        этого количества дней (через ts_epoch). Сортировка: новые первые.
        """
        try:
            filters = None
            if max_age_days is not None:
                try:
                    from mem_system.qrest import Range
                except ImportError:
                    from qrest import Range
                cutoff = int(
                    datetime.now(timezone.utc).timestamp() - max_age_days * 86400
                )
                # Qdrant range-фильтр на поле payload (gte — greater-or-equal).
                # «Свежесть» = max(возраст, последний touch): тронутые поиском
                # эпизоды остаются в окне (кривая забывания с access-омоложением).
                filters = Filter(should=[
                    FieldCondition(key="ts_epoch", range=Range(gte=cutoff)),
                    FieldCondition(key="last_access_ts", range=Range(gte=cutoff)),
                ])

            if not query:
                pts = self.core.client.scroll(
                    collection_name=EPISODES_COLLECTION,
                    limit=limit,
                    with_payload=True,
                    scroll_filter=filters,
                )
            else:
                vector = self.core._get_embedding(f"query: {query}")
                pts = self.core.client.query_points(
                    collection_name=EPISODES_COLLECTION,
                    query=vector,
                    limit=limit,
                    query_filter=filters,
                ).points or []

            results = []
            for p in (pts[0] if isinstance(pts, tuple) else pts):
                score = getattr(p, "score", 0) or 0
                payload = p.payload or {}
                if query and score < (EPISODE_THRESHOLD if min_score is None else min_score):
                    continue
                ts_epoch = payload.get("ts_epoch")
                last_acc = payload.get("last_access_ts") or 0
                results.append({
                    "content": payload.get("content", ""),
                    "tags": payload.get("tags", []),
                    "ts": payload.get("ts", "?"),
                    "score": round(score, 3),
                    "_id": p.id,
                    "_access_count": payload.get("access_count", 0),
                    # эффективная свежесть: max(возраст, последний touch)
                    "_ts_epoch": max(ts_epoch if ts_epoch is not None else 0,
                                     last_acc),
                })
            results.sort(key=lambda r: (r["_ts_epoch"], r["score"]), reverse=True)
            return results
        except Exception as e:
            print(f"[episodic] ERROR _search_episodes: {e}")
            return []

    def archive_old_episodes(self, keep_days: int = 30):
        """Сжать старые эпизоды в краткое summary (чтобы не разрасталось)."""
        from datetime import timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(days=keep_days)
        pts = self.core.client.scroll(
            collection_name=EPISODES_COLLECTION, limit=10000, with_payload=True
        )
        if isinstance(pts, tuple):
            pts = pts[0] if pts else []
        old = [p for p in pts if _parse_ts(p.payload.get("ts")) < cutoff]
        if not old:
            print(f"[episodic] nothing to archive (older than {keep_days}d)")
            return 0
        summary_parts = [f"Архив эпизодов ({len(old)} шт, до {cutoff.date()}):"]
        for p in old[:50]:  # первые 50 — остальные в count
            summary_parts.append(f"- {p.payload.get('content','')[:120]}")
        if len(old) > 50:
            summary_parts.append(f"... и ещё {len(old)-50} эпизодов (см. raw)")
        summary = "\n".join(summary_parts)
        # Сохраняем как один сжатый эпизод.
        self.add_episode(
            f"[АРХИВ] {summary}", tags=["archive", "old"]
        )
        # Удаляем старые raw-эпизоды (по hash).
        for p in old:
            try:
                ep_id = int.from_bytes(
                    hashlib.sha256(p.payload.get("content","").encode()).digest()[:8], "big"
                )
                self.core.client.delete_point(
                    collection_name=EPISODES_COLLECTION, point_id=ep_id
                )
            except Exception:
                pass
        print(f"[episodic] archived {len(old)} old episodes into summary")
        return len(old)

    # ------------------------------------------------------------------
    # 2. ГРАФ ЗНАНИЙ
    # ------------------------------------------------------------------
    def add_entity(self, name: str, kind: str = "entity", description: str = "") -> int:
        """Создать узел графа (ты, проект, IP, сервис...)."""
        key = f"{kind}:{name.lower()}"
        eid = int.from_bytes(
            hashlib.sha256(key.encode("utf-8")).digest()[:8], "big"
        )
        # ВАЖНО: не перетирать существующие links — upsert с links=[]
        # стирал все связи узла при каждом повторном add_entity (баг, найден 17.10.2026).
        existing = None
        try:
            got = self.core.client.retrieve(
                collection_name=ENTITY_COLLECTION, ids=[eid], with_payload=True
            )
            if got:
                existing = got[0]
        except Exception:
            pass
        if existing is not None:
            prev_links = (existing.payload or {}).get("links", [])
            payload = {
                "id": key,
                "kind": kind,
                "name": name,
                "description": description or (existing.payload or {}).get("description", ""),
                "links": prev_links,
            }
            return 0  # узел уже есть, links сохранены
        payload = {
            "id": key,
            "kind": kind,
            "name": name,
            "description": description,
            "links": [],  # пополняется link()
        }
        try:
            emb = self.core.embed_texts([f"passage: {name}"])[0]
            try:
                from mem_system.qrest import PointStruct
            except ImportError:
                from qrest import PointStruct
            self.core.client.upsert(
                collection_name=ENTITY_COLLECTION,
                points=[PointStruct(id=eid, vector=emb, payload=payload)],
            )
            print(f"[episodic] entity '{name}' ({kind}) ensured")
            return 1
        except Exception as e:
            print(f"[episodic] ERROR add_entity: {e}")
            raise

    def _find_entity(self, name: str):
        """Найти точку узла по имени (scroll + Python-фильтр — надёжнее query_points)."""
        pts = self.core.client.scroll(
            collection_name=ENTITY_COLLECTION,
            limit=1000,
            with_payload=True,
        )
        if isinstance(pts, tuple):
            pts = pts[0] if pts else []
        target = name.lower()
        for p in pts:
            payload = p.payload or {}
            nm = (payload.get("name") or "").lower()
            ident = (payload.get("id") or "").lower()
            if nm == target or ident == target or target in ident:
                return p
        return None

    def link(self, a: str, b: str, relation: str = "related") -> int:
        """Связать два узла графа (relation — короткое: 'owns', 'runs_on', 'uses')."""
        # Убедимся, что оба узла существуют.
        self.add_entity(a)
        self.add_entity(b)
        try:
            pa = self._find_entity(a)
            pb = self._find_entity(b)
            if not pa or not pb:
                print(f"[episodic] link failed: {a} or {b} missing")
                return 0
            links = pa.payload.get("links", [])
            pair = f"{b.lower()}:{relation}"
            if pair not in links:
                links.append(pair)
                # Обновляем только поле payload по id (вектор не трогаем).
                self.core.client.set_payload(
                    collection_name=ENTITY_COLLECTION,
                    payload={"links": links},
                    points=[pa.id],
                )
            print(f"[episodic] link {a} --{relation}--> {b}")
            return 1
        except Exception as e:
            print(f"[episodic] ERROR link: {e}")
            raise

    def search_by_entities(self, names: List[str], limit: int = 6) -> List[Dict]:
        """Найти эпизоды через связи графа: узлы -> их links -> связанные сущности.

        Логика: мы ищем не «факт по одному слову», а «всё, что связано с темой».
        1. Находим узлы по именам (scroll по всей коллекции — раньше стоял
           scroll(limit=5), который возвращал произвольные 5 узлов, и поиск
           по графу давал 0 попаданий при живых связях; исправлено 17.10.2026).
        2. Собираем все entity_id, связанные с ними (links).
        3. Ищем эпизоды, помеченные тегами этих сущностей.
        """
        related_ids = set()
        for name in names:
            # Находим узлы по имени (точный/подстрочный match по всей коллекции).
            pts = self.core.client.scroll(
                collection_name=ENTITY_COLLECTION,
                limit=1000,
                with_payload=True,
            )
            if isinstance(pts, tuple):
                pts = pts[0] if pts else []
            for p in pts:
                nm = (p.payload.get("name") or "").lower()
                # Совпадение по имени или подстроке.
                if name.lower() in nm or nm in name.lower():
                    related_ids.add(p.payload.get("id", ""))

        # 2. Собрать все entity_id, связанные с найденными узлами.
        for nid in list(related_ids):
            pa = self._find_entity(nid)
            if not pa:
                continue
            for l in pa.payload.get("links", []):
                related_ids.add(l.split(":")[0])

        # Нормализация: entity_id хранится как "kind:name" — для матчинга с
        # тегами эпизодов (теги — голые имена) добавляем имя без префикса kind.
        names_norm = set()
        for rid in related_ids:
            names_norm.add(rid)
            names_norm.add(rid.split(":", 1)[-1])

        # 3. Ищем эпизоды по тегам сущностей (эпизоды мы контролируем).
        results = []
        if names_norm:
            pts = self.core.client.scroll(
                collection_name=EPISODES_COLLECTION,
                limit=limit * 5,
                with_payload=True,
            )
            if isinstance(pts, tuple):
                pts = pts[0] if pts else []
            for p in pts:
                tags = p.payload.get("tags", [])
                # Сопоставляем тег с entity_id (нижний регистр, целиком и по префиксу).
                matched = set()
                for t in tags:
                    tl = t.lower()
                    if tl in names_norm or tl.split(":")[0] in names_norm:
                        matched.add(tl)
                if matched:
                    results.append({
                        "content": p.payload.get("content", ""),
                        "ts": p.payload.get("ts", "?"),
                        "matched_entities": sorted(matched),
                        "score": 1.0,  # эпизод точно по теме
                    })
            results.sort(key=lambda r: r["ts"], reverse=True)
        return results[:limit]

    # ------------------------------------------------------------------
    # 3. ДНЕВНИК ПРОЕКТА (на диске)
    # ------------------------------------------------------------------
    def log_to_project(self, text: str):
        """Допиать строку в project_log.md (живой контекст на диске)."""
        os.makedirs(os.path.dirname(PROJECT_LOG_PATH), exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        line = f"[{ts}] {text.strip()}\n"
        with open(PROJECT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
        print(f"[episodic] appended to project_log.md")

    def load_project_tail(self, n_lines: int = 50) -> str:
        """Прочитать последние N строк project_log.md как контекст."""
        if not os.path.exists(PROJECT_LOG_PATH):
            return ""
        with open(PROJECT_LOG_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
        return "".join(lines[-n_lines:])

    # ------------------------------------------------------------------
    # 4. ЕДИНЫЙ КОНТЕКСТ (собрать всё вместе для промпта)
    # ------------------------------------------------------------------
    def build_context(self, query: str = "", limit: int = 6) -> str:
        """Собрать эпизоды + граф + дневник в одну строку контекста."""
        blocks = ["# Контекст из эпизодической памяти (mem0 расширенная):"]

        # Эпизоды (цепочечный ассоциативный поиск — заметно точнее прямого).
        eps = self.search_chain(query, limit=6)
        if eps:
            blocks.append("Эпизоды:")
            for e in eps:
                tag = f" [{', '.join(e['tags'])}]" if e["tags"] else ""
                blocks.append(f"- {e['ts']}{tag}: {e['content']}")
        else:
            blocks.append("Эпизоды: (нет релевантных)")

        # Граф сущностей уже покрыт hop 2a внутри search_chain — отдельный блок
        # больше не нужен (дублировал те же эпизоды и тратил токены контекста).

        # Дневник проекта.
        tail = self.load_project_tail(20)
        if tail.strip():
            blocks.append("Дневник проекта (последнее):")
            for l in tail.strip().splitlines()[-10:]:
                blocks.append(f"- {l}")

        return "\n".join(blocks)


# ----------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------
def _parse_ts(ts: str) -> datetime:
    """Парсить '2026-10-03 14:22 UTC' в datetime."""
    if not ts:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.strptime(ts, "%Y-%m-%d %H:%M UTC")
        return dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def _extract_entities(text: str) -> List[str]:
    """Простой экстрактор сущностей из запроса (замена phi3 для скорости)."""
    # Ключевые паттерны — можно расширять.
    patterns = [
        r"\b(?:<HOME-CITY>|<HOME-CITY-EN>)\b",  # entity keywords: add your own toponyms/services
        r"\b(?:Discord|VK|Samba|Qdrant|mem0|OpenWrt|Kubernetes|Postgres)\b",
        r"\b(?:stor\d+|bond\d+|iSCSI|\w+cpp)\b",  # local infra naming conventions
        r"\b(?:10|192\.168)\.\d+\.\d+",           # private subnets
        r"/[a-zA-Z_][a-zA-Z0-9_/]*\.md\b",
    ]
    found = set()
    for pat in patterns:
        found.update(re.findall(pat, text))
    return list(found)


import re  # для _extract_entities


# ---------------------------------------------------------------- CLI
# Эпизоды терялись (20.11.2026), потому что `episodic.py add ...` без __main__
# молча завершался кодом 0. Точка входа обязательна: add печатает VERIFIED+id,
# при любой неудаче — ненулевой выход; спул сливается автоматически.
def _cli() -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="episodic.py",
                                 description="эпизодическая память: add/search/recent/flush")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add");    a.add_argument("text"); a.add_argument("--tags", default="")
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("-n", type=int, default=6)
    r = sub.add_parser("recent"); r.add_argument("-n", type=int, default=8)
    sub.add_parser("flush")
    args = ap.parse_args()
    m = EpisodicMemory()
    if args.cmd == "flush":
        return 0 if m.flush_spool() is not None else 1
    if args.cmd == "add":
        m.flush_spool()
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        ep_id = m.add_episode(args.text, tags or None)
        print(f"OK id={ep_id}")
        return 0
    if args.cmd == "search":
        for e in m.load_episodes(args.query, limit=args.n):
            print("-", e.get("ts", ""), "|", e.get("content", "")[:160].replace("\n", " "))
        return 0
    if args.cmd == "recent":
        # Полный обход (offset-loop) + сортировка DESC: одиночный scroll отдаёт
        # произвольную страницу, а не свежие — на большой базе «recent» показывал
        # месячную давность (питфолл 29.11, починка 30.11).
        pts, offset = [], None
        while True:
            page, nxt = m.core.client.scroll(collection_name=EPISODES_COLLECTION,
                                             limit=256, offset=offset, with_payload=True)
            pts.extend(page)
            if not nxt or nxt == offset:
                break
            offset = nxt
        for p in sorted(pts, key=lambda x: getattr(x, "payload", {}).get("ts_epoch", 0),
                        reverse=True)[:args.n]:
            pl = p.payload
            print("-", pl.get("ts", ""), "|", pl.get("content", "")[:160].replace("\n", " "))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
