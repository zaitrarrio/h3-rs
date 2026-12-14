set -u
. /root/common.sh
curl -sf -o /w/h3-bin.new @GET:h3-bin-cuda3@ && chmod +x /w/h3-bin.new && mv /w/h3-bin.new /w/h3-bin && echo 'cuda binary (check draws) ok'
timeout 900 /w/h3-bin check --backend cuda > /root/res/check2.log 2>&1; echo "check exit $?"
grep -E "FAIL|checks|nvfp4.*parts|^vsa tile(128 d64|64 d128) (gate|no-gate|qk8 )" /root/res/check2.log
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv
pack @PUT:res/c14.tgz@
