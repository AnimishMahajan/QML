import json,glob,collections,statistics as s
G=collections.defaultdict(list)
for f in sorted(glob.glob("runs/*/results.json")):
    r=json.load(open(f)); G[f.split("/")[1].rsplit("_s",1)[0]].append(r)
def ms(v): return f"{100*s.mean(v):.1f} ± {100*s.stdev(v):.1f}"
print("arm|R1|mAP|macroF1|LOO R1|best_ep|time|pairfid")
for n,rs in G.items():
    t=lambda k,p="cross_split":[r["test"][p][k] for r in rs]
    print(n, ms(t("R@1")), ms(t("mAP")), ms(t("macroF1_1nn")), ms(t("R@1","leave_one_out")),
      [r["best_epoch"] for r in rs], round(s.mean(r["train_time_s"] for r in rs)/60,1),
      round(s.mean(r["test"].get("encoding_health",{}).get("pairwise_fidelity_mean",float('nan')) for r in rs),3) if "encoding_health" in rs[0]["test"] else "-", sep="|")
print("perclass")
for n in ["main_b0","main_triplet","main_softmax","main_aqpm","main_qtriplet"]:
    print(n, [round(100*s.mean(r["test"]["cross_split_per_class_R1"][str(c)] for r in G[n]),1) for c in range(6)])
print(G["main_aqpm"][0].get("resources"), G["main_aqpm"][0]["test"].keys())
