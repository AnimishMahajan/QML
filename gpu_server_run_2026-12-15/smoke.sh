cd ~/qdml
for arm in b0 triplet softmax qtriplet aqpm; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u -m qdml.train --arm $arm --data data --out runs_smoke/$arm --smoke --workers 8 > logs/smoke_$arm.log 2>&1
  echo "== $arm exit $?"; grep -E "TEST|Error|error" logs/smoke_$arm.log | tail -3; tail -1 runs_smoke/$arm/log.jsonl 2>/dev/null | cut -c1-400
done
