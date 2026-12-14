# sourced by every command: helpers for timed runs
mkdir -p /root/res
B=/w/h3-bin; M=/w/h3-base
up() { curl -s -X PUT --upload-file "$1" "$2" >/dev/null; }
FOX='A red fox trots through fresh snow at dawn in a quiet pine forest; snow crunches softly under its paws and a light wind moves through the branches.'
# timed NAME CMD...: GPU memory sampled every 0.5 s, host peak RSS (GNU time), wall time
timed() { n=$1; shift; echo "=== $n"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /root/res/$n.mem 2>/dev/null & MP=$!
  T0=$(date +%s%3N); timeout ${TMO:-2400} /usr/bin/time -v "$@" > /root/res/$n.log 2>&1; rc=$?
  kill $MP 2>/dev/null; echo "$n exit $rc wall $(( $(date +%s%3N) - T0 )) ms peak GPU $(sort -n /root/res/$n.mem | tail -1) MiB host RSS $(awk '/Maximum resident/ {printf "%.1f GB", $6/1048576}' /root/res/$n.log)"
  grep -vE "^\s*$|fps so far" /root/res/$n.log | grep -iE "load|opened|tokens|prompt|denoise|step|decode|audio|total|error|panic|out of memory|wrote|layer 49|tables|adapter|weights" | grep -v "^\s*Maximum\|Average\|Page size" | tail -${TAILN:-14} | cut -c1-220; }
# frames NAME: frames 0 / 60 / 120 side by side, and an mp4 with the audio
frames() { ffmpeg -loglevel error -y -i /root/res/$1.y4m -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)',scale=448:-1,tile=3x1" -frames:v 1 -q:v 3 /root/res/$1.jpg
  ffmpeg -loglevel error -y -i /root/res/$1.y4m -i /root/res/$1.wav -c:v libx264 -crf 23 -pix_fmt yuv420p -c:a aac -shortest /root/res/$1.mp4 2>/dev/null; ls -la /root/res/$1.jpg | awk '{print $5, $9}'; }
# same A B: byte comparison of two clips, PSNR (Y and all) of the video
same() { a=/root/res/$1.y4m; b=/root/res/$2.y4m; [ -f $a ] && [ -f $b ] || { echo "$1 / $2: missing"; return; }
  if cmp -s $a $b; then echo "$1 == $2 (byte-identical)"; else echo "$1 vs $2: $(ffmpeg -i $a -i $b -lavfi psnr -f null - 2>&1 | grep -o 'PSNR.*')"; fi; }
# pack URL: the small results to R2
pack() { (cd /root/res && tar czf /root/res.tgz *.jpg *.log *.mem *.txt 2>/dev/null); up /root/res.tgz "$1"; echo "packed $(stat -c %s /root/res.tgz) bytes"; }
