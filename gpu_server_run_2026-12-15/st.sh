cd ~/qdml
date +%H:%M
echo "done: $(ls runs/*/DONE 2>/dev/null | wc -l) / 39"
grep -c START logs/queue.log; grep -i "empty\|fail\|error" logs/queue.log | tail -5
echo "running:"; pgrep -af "qdml.train" | grep -o "runs/[^ ]*" 
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
.venv/bin/python - <<'P'
import json,glob,collections,statistics as s
d=collections.defaultdict(list)
for f in sorted(glob.glob("runs/*/results.json")):
    r=json.load(open(f)); n=f.split("/")[1].rsplit("_s",1)[0]
    t=r.get("test",r).get("cross_split",r.get("test",{}))
    d[n].append((t.get("R@1"),t.get("mAP")))
for n,v in d.items():
    r1=[x[0] for x in v if x[0] is not None]; mp=[x[1] for x in v if x[1] is not None]
    print(f"{n:28s} n={len(v)} R1={s.mean(r1):.3f} mAP={s.mean(mp):.3f}" if r1 else n, [x for x in v])
P
