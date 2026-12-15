"""Copy the run's F32 tables (h3-runs/<run>/tables32/) into fv-weights add-only, then read every object back
and hash it against sha256.txt. Env: H3_RUN and the r2env.sh credentials (never printed)."""
import hashlib, os, sys, concurrent.futures as cf
exec(open("/home/user/h3-combo/scripts/vast/r2.py").read())
run = os.environ["H3_RUN"]; D = sys.argv[1]
src_pre = f"{run}/tables32/"; dst_pre = f"weights/h3-rs/tables/{D}/"; DB = "fv-weights"
if s3.list_objects_v2(Bucket=DB, Prefix=dst_pre).get("KeyCount", 0):
    raise SystemExit(f"{DB}/{dst_pre} exists: not touched (add-only)")
sums = s3.get_object(Bucket="h3-runs", Key=src_pre + "sha256.txt")["Body"].read().decode()
want = {l.split()[1].lstrip("*"): l.split()[0] for l in sums.splitlines() if l.strip()}
assert len(want) == 24, len(want)
def cp(name):
    s3.copy_object(Bucket=DB, Key=dst_pre + name, CopySource={"Bucket": "h3-runs", "Key": src_pre + name})
    return name
with cf.ThreadPoolExecutor(8) as ex:
    for n in ex.map(cp, sorted(want)): pass
s3.put_object(Bucket=DB, Key=dst_pre + "sha256.txt", Body=sums.encode())
print("copied", len(want), "tables + sha256.txt")
def check(name):
    h = hashlib.sha256(); size = 0
    body = s3.get_object(Bucket=DB, Key=dst_pre + name)["Body"]
    for b in iter(lambda: body.read(1 << 24), b""): h.update(b); size += len(b)
    return name, size, h.hexdigest() == want[name]
bad = []; total = 0
with cf.ThreadPoolExecutor(8) as ex:
    for name, size, ok in ex.map(check, sorted(want)):
        total += size; print(f"{'ok ' if ok else 'BAD'} {name} {size}"); ok or bad.append(name)
if bad: raise SystemExit(f"read-back mismatch: {bad}; no .complete written")
s3.put_object(Bucket=DB, Key=dst_pre + ".fv-source", Body=f"h3-runs/{run}/tables32 (h3 adaln-tables --f32, h3-rs 1e859f1)\n".encode())
s3.put_object(Bucket=DB, Key=dst_pre + ".complete", Body=b"h3-rs 2026-12-14: 24 F32 AdaLN tables, read back and sha256-checked; docs/runs/2026-12-14-runpod-pro6000-adaln-f32\n")
print(f"read back {len(want)} objects, {total} bytes, all sha256 ok; .complete written")
