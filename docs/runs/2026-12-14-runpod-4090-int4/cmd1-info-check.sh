set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,clocks.max.sm,memory.total,pcie.link.gen.max,pcie.link.width.max --format=csv
free -g | head -2; nproc; df -h / | tail -1; grep "model name" /proc/cpuinfo | head -1
cat /sys/fs/cgroup/memory.max 2>/dev/null | awk "{print \"cgroup memory.max\", \$1}"
du -sh /w/h3-base/* /w/h3-rs/plug4
apt-get install -y -qq time python3-numpy >/dev/null 2>&1 && echo "time numpy ok"
T0=$(date +%s); timeout 1800 $B check --backend cuda > /root/res/check.log 2>&1; echo "check exit $? $(( $(date +%s) - T0 )) s"
grep -iE "checks|fail" /root/res/check.log | head -20
pack @PUT:res/c1.tgz@
