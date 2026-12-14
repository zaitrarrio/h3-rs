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
export PATH=/usr/local/cargo/bin:/usr/local/cuda-13.4/bin:$PATH
FROG='<Picture 1> The green frog sits cross-legged on a yoga mat in the sunlit wooden studio, slowly breathing in and out with its eyes half closed while incense smoke curls up beside it. It opens its eyes, looks at the camera and says: <d>Breathe in, and let it go.</d> Soft ambient room tone, a gentle wind outside.'
IMG=/root/fv/artifacts/serve/e2e/gpu-check-2026-10-13/director-turbo-image/opening-image.jpg
