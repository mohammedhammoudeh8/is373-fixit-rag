#!/usr/bin/env bash
# Run ON THE SERVER from ~/fixit:  bash scripts/hosted-check.sh | tee checks-hosted.txt
# Labels: [HOSTED] = live app on the droplet. No secrets are printed.
set -u
URL=https://fixit.mohammedhammoudeh.duckdns.org
ask() { curl -s -m 60 --get --data-urlencode "q=$1" "$URL/api/ask"; }
count() { docker compose exec -T fixit python -c "import sqlite3;c=sqlite3.connect('/srv/data/fixit.sqlite3');print(c.execute('select count(*) from chunks').fetchone()[0], c.execute('select count(*) from sources').fetchone()[0], 'imported_at', c.execute('select max(imported_at) from sources').fetchone()[0])"; }
summ() { python3 -c "
import sys,json
d=json.load(sys.stdin); g=d.get('generation') or {}
print('  passages:', [(p['chunk_id'],p['score']) for p in d['passages']])
print('  model:', g.get('model'))
print('  answer:', (g.get('answer') or g.get('error') or 'NO PASSAGES -> no-guide reply')[:600].replace(chr(10),' '))
ids={p['chunk_id'] for p in d['passages']}
import re; cited=set(re.findall(r'FD-[A-Z]+-\d+#[a-z-]+', g.get('answer') or ''))
print('  citations in answer:', sorted(cited)); print('  every citation was a retrieved passage:', cited<=ids)"; }

echo "=== [HOSTED] Fix-It Desk checks · $(date -u +%Y-%m-%dT%H:%MZ)"
echo "version: $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
echo "model: $(grep ^LLM_MODEL= .env | cut -d= -f2)"
echo
echo "--- 1. Data survives a restart"
echo "before (chunks sources): $(count)"
docker compose restart fixit >/dev/null 2>&1; sleep 6
echo "after restart (chunks sources): $(count)"
echo "  (container only imports when the DB is empty, so an unchanged imported_at means the data came from the volume)"
echo "volume: $(docker volume ls -q | grep fixit-data)"
echo
echo "--- 2. Supported question"
echo 'Q: "The printer says offline and nothing prints"'; ask "The printer says offline and nothing prints" | summ
echo
echo "--- 3. Question the sources can't fully answer"
echo 'Q: "My printer is offline and also out of toner, how do I order a new cartridge?"'; ask "My printer is offline and also out of toner, how do I order a new cartridge?" | summ
echo
echo 'Q: "What is the guest Wi-Fi password?"'; ask "What is the guest Wi-Fi password?" | summ
echo
echo "--- 4. Repeat import (trusted server command) twice"
docker compose exec -T fixit python -m app.importer >/dev/null && echo "import 1 (chunks sources): $(count)"
docker compose exec -T fixit python -m app.importer >/dev/null && echo "import 2 (chunks sources): $(count)"
echo
echo "--- 5. Permissions over the public URL"
for m in POST PUT DELETE; do for p in /import /api/import /sources; do printf "  %-6s %-12s -> %s\n" $m $p "$(curl -s -o /dev/null -w '%{http_code}' -X $m $URL$p)"; done; done
for p in /.env /data/fixit.sqlite3; do printf "  GET    %-20s -> %s\n" $p "$(curl -s -o /dev/null -w '%{http_code}' $URL$p)"; done
echo "  import is only runnable via SSH (key-only, non-root user) + docker on the server"
echo "=== done"
