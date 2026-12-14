set -u
. /root/common.sh
E=$(ls /root/g1/*.safetensors | head -1)
A="--model-dir /w/h3-base --width 1344 --height 768 --frames 124 --embeds $E --seed 7 --backend cuda"
clip trim-bf16 /w/h3-bin generate --variant fasth3-trim-bf16 --variant-dir /w/fasth3-trim-8step $A --out /root/res/trim-bf16.y4m; frames trim-bf16
clip trim-bf16-mx /w/h3-bin generate --variant fasth3-trim-bf16 --variant-dir /w/fasth3-trim-8step $A --weights mxfp8 --out /root/res/trim-bf16-mx.y4m; frames trim-bf16-mx
same trim-bf16 trim-bf16-mx
tail -2 /root/hf.log
pack @PUT:res/c8.tgz@
