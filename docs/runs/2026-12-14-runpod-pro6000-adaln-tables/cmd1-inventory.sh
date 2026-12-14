set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
free -g | head -2; nproc; df -h / /workspace | cat
apt-get install -y -qq python3 >/dev/null 2>&1 && echo "python3 ok"
curl -sfL -o /w/weights https://github.com/zaitrarrio/weights-rs/releases/download/v0.3.0/weights-x86_64-linux && chmod +x /w/weights && /w/weights --version
curl -sf -o /root/plan.txt @GET:plan.txt@ && echo "plan $(wc -l < /root/plan.txt) files"
curl -sf -o /root/catalog-volume.txt @GET:catalog-volume.txt@
# The R2 trees onto the container disk (sha256 checked by weights before each rename), in the background.
nohup setsid bash -c 'T0=$(date +%s); /w/weights plan /root/plan.txt -j 32 --progress 60 > /root/fetch.log 2>&1; echo "fetch exit $? $(( $(date +%s) - T0 ))s" >> /root/fetch.log' >/dev/null 2>&1 &
echo "== volume trees (size, complete marker, revision)"
for c in $(find /workspace/weights -maxdepth 3 -name .complete | sort); do t=$(dirname "$c"); printf "%-8s %-60s rev=%s\n" "$(du -sh "$t" | cut -f1)" "${t#/workspace/weights/}" "$(head -c 41 "$t/.fv-revision" 2>/dev/null)"; done
echo "== top-level entries without .complete"
for t in /workspace/weights/*/; do [ -f "$t/.complete" ] || printf "%-8s %s [%s]\n" "$(du -sh "$t" | cut -f1)" "${t#/workspace/weights/}" "$(ls -A "$t" | head -12 | tr '\n' ' ')"; done
echo "== /workspace top"; ls -la /workspace; du -sh /workspace/* 2>/dev/null
echo "== h3-rs dirs"; for d in /workspace/h3-rs /workspace/weights/h3-rs; do [ -d $d ] && find $d -maxdepth 3 -printf "%s %p\n" | sort -k2 | head -80; done
echo "== old tables"; for f in $(find /workspace -maxdepth 5 -path '*tables*' -type f 2>/dev/null); do echo "$(stat -c %s $f) $f $(tmeta $f 2>&1 | cut -c1-200)"; done
echo "== catalog volume paths (longlive-studio)"; while read p z; do s=$(stat -c %s "/workspace/$p" 2>/dev/null || echo missing); [ "$s" = "$z" ] && echo "ok $p" || echo "BAD $p have=$s want=$z"; done < /root/catalog-volume.txt | sort | uniq -c -w 3 | head -3; while read p z; do s=$(stat -c %s "/workspace/$p" 2>/dev/null || echo missing); [ "$s" = "$z" ] || echo "BAD $p have=$s want=$z"; done < /root/catalog-volume.txt
du -sh /workspace; df -h /workspace | cat
tail -3 /root/fetch.log
