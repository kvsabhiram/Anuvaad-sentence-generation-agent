#!/usr/bin/env bash
# Live status across all 19 chat-extension language runs. Re-run this
# (via `watch`, see below) rather than reading it once -- state.json is
# re-read fresh every call, so each refresh reflects the current run.
#
#   watch -n 10 ./monitor_chat.sh

cd "$(dirname "$0")" || exit 1

LANGS="as-IN bn-IN brx-IN gu-IN hi-IN kn-IN kok-IN ks-IN mai-IN ml-IN mni-IN mr-IN ne-IN od-IN pa-IN sd-IN ta-IN te-IN ur-IN"

echo "last updated: $(date '+%Y-%m-%d %H:%M:%S')"
printf "%-7s %-12s %-8s %s\n" "lang" "state" "elapsed" "status"
echo "--------------------------------------------------------------------"

grand_total=0
for lang in $LANGS; do
  # No trailing `$lang\$` anchor: --repair (or any future flag) appended
  # after the language code would stop matching otherwise. [[:space:]]|$
  # still rules out one code being a substring of another.
  pids=$(pgrep -f "main_chat.py --language $lang([[:space:]]|\$)")
  pid_count=$(echo "$pids" | grep -c . 2>/dev/null || echo 0)
  if [ -n "$pids" ]; then
    first_pid=$(echo "$pids" | head -1)
    state="RUNNING"
    elapsed=$(ps -o etime= -p "$first_pid" | tr -d ' ')
    [ "$pid_count" -gt 1 ] && state="RUNNING(x${pid_count}!)"
  else
    state="done/stopped"
    elapsed="-"
  fi
  summary=$(.venv/bin/python3 -c "
import json
from collections import Counter
try:
    d = json.load(open('data/chat/$lang/state.json'))
    c = Counter(v['status'] for v in d['seeds'].values())
    total = sum(len(v['accepted']) for v in d['seeds'].values())
    print(f'{dict(c)} total_accepted={total}')
except FileNotFoundError:
    print('not started yet')
" 2>/dev/null)
  printf "%-7s %-12s %-8s %s\n" "$lang" "$state" "$elapsed" "$summary"
  this_total=$(echo "$summary" | grep -oP 'total_accepted=\K\d+')
  grand_total=$((grand_total + ${this_total:-0}))
done

echo "--------------------------------------------------------------------"
echo "grand total accepted across all languages so far: $grand_total"
