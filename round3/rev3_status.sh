#!/usr/bin/env bash
# Show which round-3 steps are done, running or failed.
L=~/thesis/rev3_logs
echo "done:    $(ls $L/*.done 2>/dev/null | wc -l) steps"
grep -h "FAILED" $L/queue.log 2>/dev/null
echo "last log lines:"; tail -n 3 $L/queue.log 2>/dev/null
pgrep -fa rev3_queue.sh | head -3
