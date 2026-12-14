set -u
. /root/common.sh
E=$(ls /root/g2/*.safetensors | head -1)
curl -sf -o /w/h3-bin.new @GET:h3-bin-cuda2@ && chmod +x /w/h3-bin.new && mv /w/h3-bin.new /w/h3-bin && echo 'cuda binary (fp8 lut) ok'
A="--model-dir /w/h3-base --task ref2va --ref image:/root/fox.jpg --width 1344 --height 768 --frames 124 --seed 7 --backend cuda"
clip omni-fp8 /w/h3-bin generate --variant fasth3-omni-fp8 --variant-dir /w/fasth3-omni-fp8 $A --prompt "$REF" --out /root/res/omni-fp8.y4m; frames omni-fp8
clip omni-nvfp4 /w/h3-bin generate --variant fasth3-omni-nvfp4 --variant-dir /w/fasth3-omni-nvfp4-qad $A --prompt "$REF" --out /root/res/omni-nvfp4.y4m; frames omni-nvfp4
same omni-fp8 omni-nvfp4
pack @PUT:res/c13.tgz@
