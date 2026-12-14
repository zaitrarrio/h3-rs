set -u
. /root/common.sh
ln -sfn /w/fasth3-trim-8step/vae /w/fasth3-qad-v2/vae; ls -la /w/fasth3-qad-v2/
A="--variant fasth3-qad-v2 --variant-dir /w/fasth3-qad-v2 --model-dir /w/h3-base --width 1344 --height 768 --frames 124 --seed 7 --backend cuda"
for f in bf16 int8 nvfp4; do
  E=$(ls /root/g-$f-resident/*.safetensors | head -1)
  clip qad-te-$f /w/h3-bin generate $A --embeds $E --out /root/res/qad-te-$f.y4m; frames qad-te-$f
done
same qad-te-bf16 qad-te-int8; same qad-te-bf16 qad-te-nvfp4
E=$(ls /root/g-bf16-resident/*.safetensors | head -1)
clip qad-tae /w/h3-bin generate $A --embeds $E --preview --tae /w/auxiliary/tae/taeh3.safetensors --out /root/res/qad-tae.y4m; frames qad-tae
same qad-te-bf16 qad-tae
clip qad-dec-int8 /w/h3-bin generate $A --embeds $E --vae-decoder /w/fasth3-trim-8step/vae --out /root/res/qad-dec-int8.y4m; frames qad-dec-int8
same qad-te-bf16 qad-dec-int8
clip qad-cli-nvte-nv8 /w/h3-bin generate $A --prompt "$FOX" --encoder-weights nvfp4 --encoder-nvfp4 /w/fasth3-text-encoder-nvfp4/text_encoder --vae-decoder /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4_fast --out /root/res/qad-cli-nvte-nv8.y4m; frames qad-cli-nvte-nv8
same qad-te-nvfp4 qad-cli-nvte-nv8
pack @PUT:res/c3.tgz@
