#!/usr/bin/env bash
# Ночной бэкап Qdrant (mem0) через снапшоты REST API — консистентные, без tar живой базы.
# Снапшоты пишутся внутрь контейнера (/qdrant/snapshots не примонтирован) — забираем docker cp.
# Хранение: /root/mem0_infra/backups/qdrant_snapshots_YYYY-MM-DD.tgz, ротация 14 дней.
set -uo pipefail
BASE=/root/mem0_infra
BK=$BASE/backups
CTR=qdrant_mem0
mkdir -p "$BK"
fail=0
for c in hermes_memory_optimized hermes_episodes hermes_entities hermes_memory hermes_mem0_auto; do
  curl -sf --max-time 60 -X POST "http://localhost:6333/collections/$c/snapshots?wait=true" >/dev/null \
    || { echo "snapshot $c FAILED"; fail=1; }
done
tmp=$(mktemp -d)
docker cp "$CTR:/qdrant/snapshots/." "$tmp/" || fail=1
ts=$(date +%F)
[ -n "$(ls -A "$tmp" 2>/dev/null)" ] && tar czf "$BK/qdrant_snapshots_$ts.tgz" -C "$tmp" .
rm -rf "$tmp"
# снапшоты внутри контейнера старше 3 дней — долой
docker exec "$CTR" sh -c "find /qdrant/snapshots -type f -name '*.snapshot*' -mtime +3 -delete" 2>/dev/null
find "$BK" -name 'qdrant_snapshots_*.tgz' -mtime +14 -delete
# Дальняя копия: шара qdrant-backups на Windows-хосте .12 (L:\qdrant_backups).
# Только LAN, наружу (distro-rsyncd) не публикуется. Ретеншен там — 30 дней.
REMOTE=/srv/distro/qdrant-backups
if mountpoint -q "$REMOTE"; then
  rsync -a --include='qdrant_snapshots_*.tgz' --exclude='*' "$BK/" "$REMOTE/" \
    && find "$REMOTE" -name 'qdrant_snapshots_*.tgz' -mtime +30 -delete \
    && REMOTE_ST=OK || REMOTE_ST=FAILED
else
  REMOTE_ST=SKIPPED_MOUNT_DOWN
fi
sz=$(du -h "$BK/qdrant_snapshots_$ts.tgz" 2>/dev/null | cut -f1)
n=$(ls "$BK" | grep -c 'tgz$')
echo "$(date -Is) backup $([ $fail -eq 0 ] && echo OK || echo PARTIAL) size=${sz:-0} archives=$n remote=$REMOTE_ST" >> "$BK/backup.log"
exit $fail
