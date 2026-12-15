# sourced by every command: helpers for timed clips
mkdir -p /root/res
up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }
FOX='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
REF='The red fox from the reference image sits beside a crackling campfire at night in a snowy pine forest; firelight flickers on its fur and embers drift upward.'
# clip NAME CMD...: run with GPU memory sampled, wall time, the log's timing lines
clip() { n=$1; shift; echo "=== $n"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /root/res/$n.mem 2>/dev/null & MP=$!
  T0=$(date +%s%3N); timeout 2400 "$@" > /root/res/$n.log 2>&1; rc=$?
  kill $MP 2>/dev/null; echo "$n exit $rc wall $(( $(date +%s%3N) - T0 )) ms peak $(sort -n /root/res/$n.mem | tail -1) MiB"
  grep -vE "fps so far|^\s*$" /root/res/$n.log | grep -iE "load|prompt|denoise|step|decode|audio|total|error|panic|forward|wrote|nvfp4|fp8|w4a4|vae|tables|weights" | tail -${TAILN:-14} | cut -c1-220; }
# frames NAME: frames 0 / 60 / 120 side by side, and an mp4 with the audio
frames() { ffmpeg -loglevel error -y -i /root/res/$1.y4m -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)',scale=448:-1,tile=3x1" -frames:v 1 -q:v 3 /root/res/$1.jpg
  [ -f /root/res/$1.wav ] && ffmpeg -loglevel error -y -i /root/res/$1.y4m -i /root/res/$1.wav -c:v libx264 -crf 23 -pix_fmt yuv420p -c:a aac -shortest /root/res/$1.mp4 \
    || ffmpeg -loglevel error -y -i /root/res/$1.y4m -c:v libx264 -crf 23 -pix_fmt yuv420p /root/res/$1.mp4; ls -la /root/res/$1.jpg /root/res/$1.mp4 2>&1 | awk '{print $5, $9}'; }
# same A B: byte comparison of two outputs (y4m and, when present, wav), PSNR of the video
same() { for e in y4m wav; do a=/root/res/$1.$e; b=/root/res/$2.$e; [ -f $a ] && [ -f $b ] || continue
  if cmp -s $a $b; then echo "$1.$e == $2.$e (byte-identical)"; else echo "$1.$e != $2.$e"; [ $e = y4m ] && ffmpeg -i $a -i $b -lavfi psnr -f null - 2>&1 | grep -o "PSNR.*"; fi; done; }
# pack URL: the small results (jpg, mp4, logs, memory traces) to R2
pack() { (cd /root/res && tar czf /root/res.tgz *.jpg *.mp4 *.log *.mem 2>/dev/null); up /root/res.tgz "$1"; echo "packed $(stat -c %s /root/res.tgz) bytes"; }
# tsum FILE: SHA-256 of a safetensors file's tensor payload (the bytes after the
# JSON header), so two tables can be compared whatever their metadata says
tsum() { python3 - "$1" <<'PY'
import hashlib, struct, sys
f = open(sys.argv[1], "rb"); n = struct.unpack("<Q", f.read(8))[0]; f.seek(8 + n); h = hashlib.sha256()
for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
print(h.hexdigest())
PY
}
# tmeta FILE: the h3.* metadata and the timesteps of a tables file
tmeta() { python3 - "$1" <<'PY'
import json, struct, sys
f = open(sys.argv[1], "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
m = h.get("__metadata__", {}); t = h["timesteps"]; f.seek(8 + n + t["data_offsets"][0])
u = t["shape"][0]; ts = struct.unpack(f"<{u}f", f.read(4 * u))
print(" ".join(f"{k}={v}" for k, v in sorted(m.items())), f"timesteps={u}", f"dtype={h['block.0']['dtype']}")
PY
}
# tab NAME ARGS...: `h3 adaln-tables ARGS --out /root/tables/NAME.adaln.safetensors`, timed,
# then `--check` of the file with the same arguments (the run's --tables rules, the loader's shapes)
mkdir -p /root/tables
tab() { n=$1; shift; f=/root/tables/$n.adaln.safetensors; T0=$(date +%s%3N)
  timeout 1800 /w/h3-bin adaln-tables --backend cuda "$@" --out $f > /root/res/tab-$n.log 2>&1; rc=$?
  echo "tab $n exit $rc $(( $(date +%s%3N) - T0 )) ms: $(grep -E 'timesteps|rror' /root/res/tab-$n.log | sed -E 's/\[[^]]*\]/[…]/' | tail -1)"
  /w/h3-bin adaln-tables "$@" --out $f --check 2>&1 | grep -vE "^(contract|adapter):" | tail -1; }
# tcmp A B: two tables files, row by row over their common timesteps (f16 / f32 payloads):
# identical rows, and the largest absolute difference where they differ
tcmp() { python3 - "$1" "$2" <<'PY'
import json, struct, sys
import numpy as np
def load(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n
    def get(k):
        t = h[k]; a, b = t["data_offsets"]; f.seek(base + a)
        return np.frombuffer(f.read(b - a), {"F16": np.float16, "F32": np.float32}[t["dtype"]]).reshape(t["shape"])
    return h, get
ha, ga = load(sys.argv[1]); hb, gb = load(sys.argv[2])
ta, tb = ga("timesteps"), gb("timesteps")
common = [t for t in ta if t in tb]
ia = [int(np.where(ta == t)[0][0]) for t in common]; ib = [int(np.where(tb == t)[0][0]) for t in common]
keys = [k for k in ha if k not in ("__metadata__", "timesteps")]
same = True; worst = 0.0; ndiff = 0
for k in keys:
    if k not in hb: print("missing", k); same = False; continue
    a = ga(k)[ia].astype(np.float32); b = gb(k)[ib].astype(np.float32)
    d = np.abs(a - b); nd = int((d > 0).sum()); ndiff += nd; worst = max(worst, float(d.max()))
print(f"timesteps {len(ta)} / {len(tb)}, common {len(common)}; {len(keys)} tensors; {'IDENTICAL rows' if ndiff == 0 and same else f'{ndiff} values differ, max |diff| {worst:.3g}'}")
PY
}
