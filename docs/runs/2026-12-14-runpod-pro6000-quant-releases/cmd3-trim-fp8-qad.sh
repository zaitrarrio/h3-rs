set -u
. /root/common.sh
until grep -q "hf exit" /root/hf.log 2>/dev/null; do sleep 15; done; until [ /root/hf-sha.log -nt /root/hf.log ] && grep -q "sha exit" /root/hf-sha.log; do sleep 15; done
tail -3 /root/hf.log; grep -v ": OK$" /root/hf-sha.log; grep -c ": OK$" /root/hf-sha.log
du -sh /w/fasth3-*
for t in fasth3-trim-8step-fp8 fasth3-qad-v2; do ln -sfn /w/fasth3-trim-8step/vae /w/$t/vae; done
E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir /w/h3-base --width 1344 --height 768 --frames 124 --embeds $E --seed 7 --backend cuda"
clip trim-fp8 /w/h3-bin generate --variant fasth3-trim-fp8 --variant-dir /w/fasth3-trim-8step-fp8 $A --out /root/res/trim-fp8.y4m; frames trim-fp8
same trim-bf16 trim-fp8
clip qad /w/h3-bin generate --variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2 $A --out /root/res/qad.y4m; frames qad
clip qad-a16 env H3_NVFP4_A4=0 /w/h3-bin generate --variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2 $A --out /root/res/qad-a16.y4m; frames qad-a16
same qad qad-a16
pack @PUT:res/c9.tgz@
