cd ~/qdml
pkill -f "bash.*smoke.sh"; pkill -f "runs_smoke"; sleep 3
setsid nohup bash smoke.sh > logs/smoke_all.log 2>&1 0<&- &
sleep 2; pgrep -af "smoke.sh" | head -2
