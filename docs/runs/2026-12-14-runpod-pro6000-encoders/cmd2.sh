set -u
. /root/common.sh
until grep -q "sha exit" /root/hf-sha.log 2>/dev/null; do sleep 15; done
tail -2 /root/hf.log; cat /root/hf-sha.log; du -sh /w/fasth3-text-encoder-nvfp4 /w/fasth3-vae-decoder-nvfp4
(cd /w && find fasth3-text-encoder-nvfp4 fasth3-vae-decoder-nvfp4 -type f ! -name '*.safetensors' -exec sha256sum {} +) | tee /root/res/hf-small-sha.txt
if grep -q 'sha exit 0' /root/hf-sha.log; then curl -sf -o /root/publish.sh @GET:publish.sh@ && nohup setsid bash -c 'T0=$(date +%s); bash /root/publish.sh > /root/res/publish.log 2>&1; echo "publish exit $? $(( $(date +%s) - T0 ))s" >> /root/res/publish.log' >/dev/null 2>&1 & echo 'publish started'; else echo 'sha FAILED: not publishing'; fi
curl -sf -o /root/cmp.py @GET:cmp.py@; pip install -q numpy 2>&1 | tail -1
T0=$(date +%s); timeout 1800 /w/h3-bin check --backend cuda > /root/res/check.log 2>&1; echo "check exit $? $(( $(date +%s) - T0 )) s"
grep -iE "checks|fail" /root/res/check.log | head
T0=$(date +%s); /w/h3-bin quantize-encoder --model-dir /w/h3-base > /root/res/quantize-encoder.log 2>&1; echo "quantize-encoder exit $? $(( $(date +%s) - T0 )) s"; du -sh /w/h3-base/text_encoder_int8
NV="--encoder-nvfp4 /w/fasth3-text-encoder-nvfp4/text_encoder"
for f in bf16 int8 nvfp4; do
  X=; [ $f = nvfp4 ] && X="$NV"
  for m in resident stream; do
    TAILN=6 clip enc-$f-$m /w/h3-bin encode --model-dir /w/h3-base --backend cuda --encoder $m --encoder-weights $f $X --prompt "$FOX" --out-dir /root/g-$f-$m
  done
done
python3 /root/cmp.py /root/g-bf16-resident /root/g-bf16-stream /root/g-int8-resident /root/g-int8-stream /root/g-nvfp4-resident /root/g-nvfp4-stream | tee /root/res/enc-cmp.log
pack @PUT:res/c2.tgz@
