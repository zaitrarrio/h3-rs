set -u
. /root/common.sh
curl -sf -o /w/h3-bin.new @GET:h3-bin-cuda@ && chmod +x /w/h3-bin.new && mv /w/h3-bin.new /w/h3-bin && echo 'cuda binary ok'
T0=$(date +%s); timeout 1800 /w/h3-bin check --backend cuda > /root/res/check.log 2>&1; echo "check exit $? $(( $(date +%s) - T0 )) s"
grep -iE "checks|fail" /root/res/check.log | head; grep -E "parts|act-scale|w4a4" /root/res/check.log
T0=$(date +%s); /w/h3-bin encode --model-dir /w/h3-base --backend cuda --prompt "$FOX" --out-dir /root/g1 > /root/res/encode1.log 2>&1; echo "encode fox exit $? $(( $(date +%s) - T0 )) s"
T0=$(date +%s); /w/h3-bin encode --model-dir /w/h3-base --backend cuda --prompt "$REF" --out-dir /root/g2 > /root/res/encode2.log 2>&1; echo "encode ref exit $? $(( $(date +%s) - T0 )) s"
ls -la /root/g1 /root/g2
tail -2 /root/hf.log; pack @PUT:res/c7.tgz@
