#!/usr/bin/env bash
# Progress of the revision queue: finished steps, the running step and its last lines, output sizes.
L=~/thesis/rev_logs
echo "== finished steps =="; ls "$L"/*.done 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/.done$//' | tr '\n' ' '; echo
[ -f "$L/QUEUE_FAILED" ] && echo "!! QUEUE FAILED: see the last [FAILED] line in $L/queue.log"
[ -f "$L/QUEUE_DONE" ] && echo "== QUEUE DONE =="
echo "== queue log (last 3) =="; tail -n 3 "$L/queue.log" 2>/dev/null
cur=$(grep "\[start\]" "$L/queue.log" 2>/dev/null | tail -1 | awk '{print $2}')
if [ -n "$cur" ] && [ ! -f "$L/$cur.done" ]; then
  echo "== running: $cur (last 4 lines) =="; tail -n 4 "$L/$cur.log"
fi
echo "== tracebacks in logs =="; grep -l Traceback "$L"/*.log 2>/dev/null || echo none
echo "== output rows =="; wc -l ~/thesis/loao/rev_*.csv ~/thesis/loao/results_*.csv ~/thesis/loao/pitfalls_*.csv 2>/dev/null
pgrep -af "rev_queue.sh" >/dev/null && echo "queue process: RUNNING" || echo "queue process: not running"
