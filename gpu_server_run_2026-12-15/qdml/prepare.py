"""Turn the VOC detection zip into a metric-learning corpus of defect crops.

* one crop per annotated box, +15% context on each side, square-padded (black),
  long side capped at 384 px (never upscaled); boxes whose long side < 24 px are dropped
* boxes are in RAW pixel orientation, so images are opened WITHOUT EXIF transpose
  (14 frames carry an EXIF rotation tag); real image size is used, not the xml size
* split 7:2:1 by GROUP: frames whose perceptual hashes are within --ham bits are
  unioned (CCTV near-duplicates), so no near-identical scene spans two splits;
  groups are assigned greedily, stratified by the group's majority class, seeded
* per-crop condition attributes: brightness, contrast, sharpness (var of Laplacian),
  scale_frac (box area / frame area), src_pixels

Writes <out>/crops/<crop_id>.jpg, <out>/manifest.csv, <out>/dataset_meta.json
"""
import argparse
import hashlib
import io
import json
import os
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from multiprocessing import Pool

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = None

CLASSES = {  # pinyin code -> (index, English name); meanings confirmed by eye on sample frames
    "bj_bpmh": (0, "blurred_meter_dial"),
    "bj_wkps": (1, "damaged_meter_housing"),
    "hxq_gjbs": (2, "silica_gel_discoloration"),
    "hxq_gjtps": (3, "fractured_silica_gel_body"),
    "gbps": (4, "damaged_cover_plate"),
    "bjdsyc": (5, "abnormal_meter_reading"),
}

ZIP = None


def _zip(path):
    global ZIP
    if ZIP is None:
        ZIP = zipfile.ZipFile(path)
    return ZIP


def process_frame(args):
    zpath, stem, out_dir, context, min_box, save_size = args
    z = _zip(zpath)
    root = ET.fromstring(z.read(f"bdz-xml-6/Annotations/{stem}.xml"))
    img = Image.open(io.BytesIO(z.read(f"bdz-xml-6/JPEGImages/{stem}.jpg")))
    img.load()
    img = img.convert("RGB")  # no exif_transpose: boxes are in raw orientation
    W, H = img.size
    ph = str(imagehash.phash(img.convert("L").resize((256, 256)), hash_size=8))
    rows, skipped = [], Counter()
    for k, ob in enumerate(root.findall("object")):
        name = ob.findtext("name").strip()
        if name not in CLASSES:
            skipped["unknown_class:" + name] += 1
            continue
        b = ob.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(t)) for t in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
        bw, bh = x2 - x1, y2 - y1
        if max(bw, bh) < min_box or bw <= 1 or bh <= 1:
            skipped["tiny_box"] += 1
            continue
        cx1, cy1 = max(0, x1 - context * bw), max(0, y1 - context * bh)
        cx2, cy2 = min(W, x2 + context * bw), min(H, y2 + context * bh)
        crop = img.crop((int(cx1), int(cy1), int(np.ceil(cx2)), int(np.ceil(cy2))))
        cw, ch = crop.size
        side = max(cw, ch)
        sq = Image.new("RGB", (side, side))
        sq.paste(crop, ((side - cw) // 2, (side - ch) // 2))
        if side > save_size:
            sq = sq.resize((save_size, save_size), Image.BICUBIC)
        g = np.asarray(crop.convert("L"), dtype=np.float32) / 255.0
        lap = (g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1])
        cid = hashlib.sha1(f"{stem}|{k}".encode()).hexdigest()[:12]
        sq.save(os.path.join(out_dir, "crops", cid + ".jpg"), quality=95)
        idx, cname = CLASSES[name]
        rows.append(dict(crop_id=cid, path=f"crops/{cid}.jpg", label=idx, class_name=cname,
                         code=name, source_image=stem, box_index=k,
                         x1=cx1, y1=cy1, x2=cx2, y2=cy2, src_w=W, src_h=H, src_pixels=W * H,
                         crop_side=sq.size[0], scale_frac=(bw * bh) / (W * H),
                         brightness=float(g.mean()), contrast=float(g.std()),
                         sharpness=float(lap.var()) if lap.size else 0.0))
    return stem, ph, (W, H), rows, skipped


def group_frames(stems, hashes, ham):
    bits = np.array([[int(c, 16) >> s & 1 for c in h for s in (3, 2, 1, 0)] for h in hashes], dtype=np.uint8)
    n = len(stems)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = 0
    for i in range(n):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.nonzero(d <= ham)[0] + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[ri] = rj
            pairs += 1
    return [find(i) for i in range(n)], pairs


def assign_splits(df, seed, ratios=(0.7, 0.2, 0.1)):
    """Greedy grouped stratified split at crop level: big groups first, each group goes to the
    split furthest below its target share for the group's majority class."""
    rng = np.random.RandomState(seed)
    names = ["train", "val", "test"]
    groups = df.groupby("group")
    info = []
    for g, d in groups:
        maj = d.label.value_counts().idxmax()
        info.append((g, maj, len(d), rng.rand()))
    info.sort(key=lambda t: (-t[2], t[3]))
    tot = df.label.value_counts().to_dict()
    have = {c: np.zeros(3) for c in tot}
    out = {}
    for g, maj, n, _ in info:
        deficit = np.array(ratios) * tot[maj] - have[maj]
        s = int(np.argmax(deficit))
        out[g] = names[s]
        have[maj][s] += n
    return df.group.map(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--context", type=float, default=0.15)
    ap.add_argument("--min-box", type=int, default=24)
    ap.add_argument("--save-size", type=int, default=384)
    ap.add_argument("--ham", type=int, default=10, help="phash Hamming radius for near-duplicate frames")
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
    stems = sorted(os.path.basename(n)[:-4] for n in zipfile.ZipFile(a.zip).namelist()
                   if n.startswith("bdz-xml-6/Annotations/") and n.endswith(".xml"))
    jobs = [(a.zip, s, a.out, a.context, a.min_box, a.save_size) for s in stems]
    with Pool(a.workers) as p:
        res = p.map(process_frame, jobs, chunksize=8)
    rows, skipped, hashes, sizes = [], Counter(), [], {}
    for stem, ph, wh, r, sk in res:
        rows += r
        skipped.update(sk)
        hashes.append(ph)
        sizes[stem] = wh
    roots, pairs = group_frames(stems, hashes, a.ham)
    gmap = dict(zip(stems, roots))
    df = pd.DataFrame(rows)
    df["group"] = df.source_image.map(gmap)
    df["phash"] = df.source_image.map(dict(zip(stems, hashes)))
    df["split"] = assign_splits(df, a.seed)
    # integrity: no frame and no near-duplicate group in two splits
    assert df.groupby("source_image").split.nunique().max() == 1
    assert df.groupby("group").split.nunique().max() == 1
    df.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    gs = df.groupby("group").source_image.nunique()
    meta = dict(
        source_zip=os.path.abspath(a.zip), n_frames=len(stems), n_crops=len(df),
        frames_with_crops=int(df.source_image.nunique()), skipped=dict(skipped),
        classes={v[1]: v[0] for v in CLASSES.values()}, codes={k: v[1] for k, v in CLASSES.items()},
        context=a.context, min_box=a.min_box, save_size=a.save_size, ham=a.ham, seed=a.seed,
        n_groups=int(df.group.nunique()), near_dup_pairs=int(pairs),
        frames_in_multi_frame_groups=int(gs[gs > 1].sum()), largest_group_frames=int(gs.max()),
        per_split_class=df.groupby(["split", "class_name"]).size().unstack(fill_value=0).to_dict(),
        split_ratio=(df.split.value_counts(normalize=True).round(3).to_dict()),
        distinct_source_resolutions=len(set(sizes.values())),
        frac_boxes_under_2pct_of_frame=float((df.scale_frac < 0.02).mean()),
    )
    with open(os.path.join(a.out, "dataset_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
