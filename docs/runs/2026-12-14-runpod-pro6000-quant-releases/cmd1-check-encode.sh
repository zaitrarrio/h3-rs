set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
df -h / | tail -1; free -g | head -2
curl -sf -o /root/hf-plan.txt @GET:hf-plan.txt@ && curl -sf -o /root/hf-sha256.txt @GET:hf-sha256.txt@ && curl -sf -o /root/fox.jpg @GET:fox.jpg@ && echo "inputs ok"
nohup setsid bash -c 'T0=$(date +%s); /w/weights plan /root/hf-plan.txt -j 16 --progress 60 > /root/hf.log 2>&1; echo "hf exit $? $(( $(date +%s) - T0 ))s" >> /root/hf.log; sha256sum -c /root/hf-sha256.txt > /root/hf-sha.log 2>&1; echo "sha exit $?" >> /root/hf-sha.log' > /dev/null 2>&1 &
ls /w; du -sh /w/h3-base /w/fasth3-trim-8step
T0=$(date +%s); timeout 1800 /w/h3-bin check --backend cuda > /root/res/check.log 2>&1; echo "check exit $? $(( $(date +%s) - T0 )) s"
grep -iE "checks|fail" /root/res/check.log | head; grep -E "parts|act-scale|w4a4" /root/res/check.log
T0=$(date +%s); /w/h3-bin encode --model-dir /w/h3-base --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode1.log 2>&1; echo "encode fox exit $? $(( $(date +%s) - T0 )) s"
T0=$(date +%s); /w/h3-bin encode --model-dir /w/h3-base --backend cuda --prompt "$REF" --out-dir /root/g2 > /root/res/encode2.log 2>&1; echo "encode ref exit $? $(( $(date +%s) - T0 )) s"
ls -la /root/g1 /root/g2
tail -2 /root/hf.log
pack @PUT:res/c1.tgz@
