import json,glob,collections,statistics as s
r=json.load(open("runs/main_aqpm_s0/results.json"))
def keys(d,p=""):
    for k,v in d.items():
        if isinstance(v,dict) and p.count("/")<2: keys(v,p+k+"/")
        else: print(p+k, v if not isinstance(v,(list,dict)) else type(v).__name__)
keys(r)
