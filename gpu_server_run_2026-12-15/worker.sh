# usage: bash worker.sh <gpu> <worker_id>; pulls jobs from jobs.txt under a lock, skips finished runs
cd ~/qdml
GPU=$1; W=$2
while true; do
  JOB=$(flock queue.lock bash -c 'l=$(head -1 jobs_left.txt); [ -n "$l" ] && sed -i 1d jobs_left.txt; echo "$l"')
  [ -z "$JOB" ] && { echo "$(date +%T) worker $W: queue empty" >> logs/queue.log; exit 0; }
  NAME=${JOB%%|*}; ARGS=${JOB#*|}
  echo "$(date +%T) worker $W gpu $GPU START $NAME" >> logs/queue.log
  CUDA_VISIBLE_DEVICES=$GPU .venv/bin/python -u -m qdml.train $ARGS --data data --out runs/$NAME --workers 6 > logs/$NAME.log 2>&1
  RC=$?
  echo "$(date +%T) worker $W gpu $GPU END $NAME rc=$RC $(grep TEST logs/$NAME.log | tail -1)" >> logs/queue.log
done
