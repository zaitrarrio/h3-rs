set -u
. /root/common.sh
curl -sf -o /w/h3-main @GET:h3-main-cuda@ && chmod +x /w/h3-main && echo 'main binary ok'
timeout 900 /w/h3-main check --backend cuda > /root/res/check-main.log 2>&1; echo "main check exit $?"; grep -E "FAIL|checks failed" /root/res/check-main.log
H3_CUDA_SCALAR_ATTN=1 timeout 900 /w/h3-bin check --backend cuda > /root/res/check-scalar.log 2>&1; echo "branch check (scalar attn) exit $?"; grep -E "FAIL|checks failed" /root/res/check-scalar.log
pack @PUT:res/c11.tgz@
