# cmp.py REF DIR...: relative L2 error and cosine of each gallery's embedding against REF's
import glob, json, struct, sys
import numpy as np
def load(d):
    f = sorted(glob.glob(d + "/*.safetensors"))[0]
    b = open(f, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n])
    k = [k for k in h if k != "__metadata__"][0]; t = h[k]; s, e = t["data_offsets"]
    dt = {"F32": np.float32, "F16": np.float16, "BF16": None}[t["dtype"]]
    return np.frombuffer(b[8 + n + s:8 + n + e], dtype=dt).astype(np.float64).reshape(t["shape"]), t["shape"]
r, rs = load(sys.argv[1])
for d in sys.argv[2:]:
    x, xs = load(d)
    if xs != rs: print(d, "shape", xs, "vs", rs); continue
    rel = np.linalg.norm(x - r) / np.linalg.norm(r)
    cos = (x * r).sum() / np.linalg.norm(x) / np.linalg.norm(r)
    rows = (x * r).sum(-1) / np.linalg.norm(x, axis=-1) / np.linalg.norm(r, axis=-1)
    print(f"{d}: shape {xs} rel {rel:.4e} cos {cos:.6f} min row cos {rows.min():.6f}")
