set -u
. /root/common.sh
# h3: FastH3 Omni (base VAE family) with the released decoder and with TAEH3, same seed
A="--variant fasth3-omni --variant-dir /w/fasth3-omni-8step-v1 --model-dir /w/h3-base --task ref2va --ref image:$IMG --width 1344 --height 768 --frames 124 --seed 7 --backend cuda"
clip omni /w/h3-bin generate $A --prompt "$FROG" --out /root/res/omni.y4m; frames omni
clip omni-tae /w/h3-bin generate $A --prompt "$FROG" --preview --tae /w/auxiliary/tae/taeh3.safetensors --out /root/res/omni-tae.y4m; frames omni-tae
same omni omni-tae
pack @PUT:res/c5.tgz@
