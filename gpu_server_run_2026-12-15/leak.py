import pandas as pd, numpy as np, zipfile, io
from PIL import Image
m = pd.read_csv("data/manifest.csv")
f = m.drop_duplicates("source_image")[["source_image","phash","split"]].reset_index(drop=True)
bits = np.array([[int(c,16)>>s&1 for c in h for s in (3,2,1,0)] for h in f.phash],dtype=np.uint8)
sp = f.split.values
cnt = {}
ex = {}
for i in range(len(f)):
    d = (bits[i+1:]!=bits[i]).sum(1)
    for j in np.nonzero((d>=13)&(d<=18))[0]+i+1:
        if sp[i]!=sp[j]:
            k=int(d[j-i-1]); cnt[k]=cnt.get(k,0)+1; ex.setdefault(k,[]).append((f.source_image[i],f.source_image[j]))
print("cross-split frame pairs by phash distance:", dict(sorted(cnt.items())))
z = zipfile.ZipFile("raw/substation.zip")
for k in (12,14,16):
    if k in ex:
        a,b = ex[k][0]
        ims=[Image.open(io.BytesIO(z.read(f"bdz-xml-6/JPEGImages/{s}.jpg"))).convert("RGB").resize((320,240)) for s in (a,b)]
        c=Image.new("RGB",(640,240)); c.paste(ims[0],(0,0)); c.paste(ims[1],(320,0)); c.save(f"/tmp/pair_{k}.jpg")
        print(k,a,b)
