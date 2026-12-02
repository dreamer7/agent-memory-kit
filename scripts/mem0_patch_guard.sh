#!/bin/bash
# mem0_patch_guard.sh — сторож A1-батчинга (sync_batch_turns) в плагине mem0.
# `hermes plugins install mem0` / `hermes update` затирают ~/.hermes/plugins/mem0/__init__.py
# стоковой версией → молча возвращаем по LLM-вызову экстрактора на каждый ход.
# Логика: нет маркера патча в рабочем файле → если апстрим не менялся (sha256 совпал с
# .orig-20261202), восстановить снапшот запатченного; иначе — громкий alert, руками.
set -u
D=/root/.hermes/plugins/mem0
CUR=$D/__init__.py
PATCHED=$D/__init__.py.patched-20261202
ORIG=$D/__init__.py.orig-20261202
LOG=/root/logs/mem0_patch_guard.log
mkdir -p /root/logs
ts(){ date '+%F %T'; }
if [ ! -f "$CUR" ]; then echo "$(ts) ERROR: plugin file missing" >>"$LOG"; exit 1; fi
if grep -q sync_batch_turns "$CUR"; then
  echo "$(ts) OK: A1 batch patch present" >>"$LOG"
  exit 0
fi
# патч потерян
if [ ! -f "$PATCHED" ] || [ ! -f "$ORIG" ]; then
  echo "$(ts) ALERT: patch lost AND no snapshot/backup to restore — manual merge needed" >>"$LOG"
  exit 1
fi
h_cur(){ sha256sum "$1" | cut -d' ' -f1; }
if [ "$(h_cur "$CUR")" = "$(h_cur "$ORIG")" ]; then
  cp "$CUR" "$CUR.unpatched-$(date +%Y%m%d)"
  cp "$PATCHED" "$CUR"
  echo "$(ts) RESTORED patched __init__.py (upstream unchanged). Effect after gateway restart." >>"$LOG"
else
  echo "$(ts) ALERT: patch lost AND upstream __init__.py changed vs orig backup — manual merge: diff $ORIG $CUR, re-apply A1 block" >>"$LOG"
  exit 1
fi
python3 -c "import ast;ast.parse(open('$CUR').read())" || echo "$(ts) ALERT: restored file fails ast.parse" >>"$LOG"
