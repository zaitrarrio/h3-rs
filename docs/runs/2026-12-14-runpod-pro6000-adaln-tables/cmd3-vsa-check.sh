set -u
# progress: the output so far goes up every 30 s (the boot uploads it only at the end)
(while sleep 30; do up /root/out.log "$OUT_URL"; done) & PROG=$!
. /root/common.sh
# Coordinator's request: the vsa-fix branch's CUDA check (h3-vsa 46a63f9) and its near-tie probe (scratch build).
curl -sf -o /w/h3-vsa @GET:h3-vsa@ && curl -sf -o /w/h3-vsa-probe @GET:h3-vsa-probe@ && chmod +x /w/h3-vsa /w/h3-vsa-probe && echo "binaries ok"
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader | tee /root/res/vsa-card.txt
T0=$(date +%s); timeout 2400 /w/h3-vsa check --backend cuda > /root/res/gpu-check.log 2>&1; echo "check exit $? $(( $(date +%s) - T0 )) s"
grep -iE "checks|FAIL" /root/res/gpu-check.log | tail -15
T0=$(date +%s); timeout 2400 /w/h3-vsa-probe check --backend cuda > /root/res/gpu-probe-full.log 2>&1; echo "probe exit $? $(( $(date +%s) - T0 )) s"
grep -E "^(vsa|PROBE)|checks" /root/res/gpu-probe-full.log > /root/res/gpu-probe.log; wc -l /root/res/gpu-probe.log; tail -3 /root/res/gpu-probe.log
(cd /root/res && tar czf /root/vsa.tgz vsa-card.txt gpu-check.log gpu-probe.log) && up /root/vsa.tgz @PUT:res/vsa.tgz@ && echo packed
kill $PROG
