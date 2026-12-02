#!/usr/bin/env python3
"""Resident embedding service for mem_system.

Держит FastEmbed paraphrase-multilingual-mpnet-base-v2 в памяти постоянно,
чтобы каждый разовый скрипт mem_system не платил ~3 с загрузку модели.

Endpoints (только localhost):
  GET  /health  -> {"ok":true,"model":...,"requests":N,"texts":N,"uptime_s":...}
  POST /embed   -> {"texts": [str, ...]} => {"vectors": [[768 floats], ...]}

Порт: 127.0.0.1:8100 (override: MEM0_EMBED_PORT). Юнит systemd: mem0-embed.service.
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Постоянный кэш модели (переустановка по умолчанию FastEmbed — /tmp, tmpfs:
# слетает после перезагрузки VM и стоит ~1 ГБ RAM).
os.environ.setdefault("FASTEMBED_CACHE_PATH", "/opt/fastembed_cache")

from fastembed import TextEmbedding

MODEL = os.getenv("EMBEDDING_MODEL_NAME",
                  "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
PORT = int(os.getenv("MEM0_EMBED_PORT", "8100"))
PARALLEL = int(os.getenv("EMBEDDING_PARALLEL", "6"))

_t0 = time.time()
_model = TextEmbedding(model_name=MODEL, parallel=PARALLEL)
_LOCK = threading.Lock()  # onnxruntime-сессию сериализуем: батчи не пересекаются
_stats = {"requests": 0, "texts": 0}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {
                "ok": True, "model": MODEL,
                "requests": _stats["requests"], "texts": _stats["texts"],
                "uptime_s": round(time.time() - _t0),
            })
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/embed", "/v1/embeddings"):
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/v1/embeddings":
                # OpenAI-совместимый эндпоинт (для mem0-плагина Hermes и прочих клиентов).
                inp = body.get("input", body.get("texts"))
                if isinstance(inp, str):
                    inp = [inp]
                if not isinstance(inp, list) or not all(isinstance(t, str) for t in inp):
                    return self._send(400, {"error": "input must be str or list[str]"})
                with _LOCK:
                    vectors = [[float(x) for x in v] for v in _model.embed(inp)]
                _stats["requests"] += 1
                _stats["texts"] += len(inp)
                return self._send(200, {
                    "object": "list", "model": MODEL,
                    "data": [{"object": "embedding", "index": i, "embedding": vec}
                             for i, vec in enumerate(vectors)],
                    "usage": {"prompt_tokens": sum(len(t) for t in inp), "total_tokens": 0},
                })
            if self.path != "/embed":
                return self._send(404, {"error": "not found"})
            texts = body.get("texts")
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                return self._send(400, {"error": "texts must be list[str]"})
            with _LOCK:
                vectors = [[float(x) for x in v] for v in _model.embed(texts)]
            _stats["requests"] += 1
            _stats["texts"] += len(texts)
            self._send(200, {"vectors": vectors})
        except Exception as exc:  # любой сбой -> 500, клиент уйдёт на локальный фолбэк
            self._send(500, {"error": str(exc)})

    def log_message(self, *args):
        pass  # тишина в journal, статистика — через /health


if __name__ == "__main__":
    print(f"embed model loaded: {MODEL} in {time.time() - _t0:.1f}s "
          f"(parallel={PARALLEL}), listening on 127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
