cd ~/qdml && mkdir -p runs logs && cp jobs.txt jobs_left.txt && : > logs/queue.log
for w in 0 1 2 3; do setsid nohup bash worker.sh $((w % 2)) $w > logs/worker$w.out 2>&1 0<&- & done
sleep 2; pgrep -af worker.sh
