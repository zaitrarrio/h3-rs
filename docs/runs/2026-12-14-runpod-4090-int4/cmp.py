# cmp.py DIR REF: relative L2 error (and max abs) of every gallery's embeddings against REF's, per prompt
import json, os, struct, sys
import numpy as np
def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; data = f.read()
    t = h["prompt_embeds"]; a, b = t["data_offsets"]
    dt = {"F16": np.float16, "F32": np.float32}[t["dtype"]]
    return np.frombuffer(data[a:b], dtype=dt).astype(np.float64).reshape(t["shape"])
d, ref = sys.argv[1], sys.argv[2]
gal = lambda g: json.load(open(os.path.join(d, g, "gallery.json")))["prompts"]
R = {p["prompt"]: load(os.path.join(d, ref, p["file"])) for p in gal(ref)}
for g in sorted(os.listdir(d)):
    if g == ref or not os.path.exists(os.path.join(d, g, "gallery.json")): continue
    errs = []
    for p in gal(g):
        if p["prompt"] not in R: continue
        a, b = R[p["prompt"]], load(os.path.join(d, g, p["file"]))
        errs.append(np.linalg.norm(a - b) / np.linalg.norm(a))
    print(f"{g:16s} vs {ref}: rel L2 per prompt " + " ".join(f"{e:.3e}" for e in errs) + (f"  mean {np.mean(errs):.3e}" if errs else ""))
