#!/usr/bin/env python3
"""Миграция mem0: bge-small-en-v1.5 (384) -> paraphrase-multilingual-mpnet-base-v2 (768).
Скроллит все 4 коллекции, пересоздаёт с size=768, переиндексирует payload с теми же id."""
import sys, time
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from fastembed import TextEmbedding

NEW_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
import os
COLLS = os.environ.get("COLLS", "mem0_auto,episodes,entities,memory").split(",")

client = QdrantClient(host="localhost", port=6333)
print("Loading new embedding model...", flush=True)
t0 = time.time()
model = TextEmbedding(model_name=NEW_MODEL, parallel=6)
print(f"model loaded in {time.time()-t0:.1f}s", flush=True)

def embed_text(coll, payload):
    """Текст, из которого строился вектор (совпадает с core.py/episodic.py)."""
    c = payload.get("content") or payload.get("name") or ""
    if coll.endswith("entities"):
        return f"passage: {payload.get('name','')}"
    return f"passage: {c}"

total = 0
for coll in COLLS:
    if not client.collection_exists(coll):
        print(f"{coll}: missing, skip")
        continue
    pts, _ = client.scroll(collection_name=coll, limit=10000, with_payload=True)
    records = [(p.id, p.payload or {}) for p in pts]
    print(f"{coll}: {len(records)} points scrolled", flush=True)
    if not records:
        client.recreate_collection(collection_name=coll,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE))
        continue
    texts = [embed_text(coll, pl) for _, pl in records]
    vecs = list(model.embed(texts))
    client.recreate_collection(collection_name=coll,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE))
    new_pts = [PointStruct(id=pid, vector=list(v), payload=pl)
               for (pid, pl), v in zip(records, vecs)]
    client.upsert(collection_name=coll, points=new_pts)
    info = client.get_collection(coll)
    print(f"{coll}: re-indexed {len(new_pts)} -> points_count={info.points_count}, "
          f"vector_size={info.config.params.vectors.size}", flush=True)
    total += len(new_pts)
print(f"DONE, {total} points migrated", flush=True)
