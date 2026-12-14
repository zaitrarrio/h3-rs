set -u
. /root/common.sh
mkdir -p /root/res/rt
R="/w/h3-bin vae-roundtrip --backend cuda --model-dir /w/h3-base --input /root/res/qad-te-bf16.y4m --out-dir /root/res/rt --repeat 2"
TAILN=30 clip rt-all $R --vae-dir /w/fasth3-trim-8step/vae --release-decoder /w/fasth3-trim-8step/vae/minimax_h3_video_vae_int8_convrot.safetensors --release-decoder /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4/decoder-nvfp4.safetensors --release-decoder /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors --fast-vae /w/open-h3-regenerate-2k/vae_fast/fast_h3_vae_noncausal_24l.safetensors --tae /w/auxiliary/tae/taeh3.safetensors
grep -E "^decoder|base vs|dB|GB" /root/res/rt-all.log | cut -c1-250
ls -la /root/res/rt
for f in /root/res/rt/*.y4m; do n=$(basename $f .y4m); ffmpeg -loglevel error -y -i $f -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)',scale=448:-1,tile=3x1" -frames:v 1 -q:v 3 /root/res/rt-$n.jpg; done
# each decoder alone, for its own peak (nvidia-smi) and time
for d in "--vae-dir /w/fasth3-trim-8step/vae" "--release-decoder /w/fasth3-trim-8step/vae/minimax_h3_video_vae_int8_convrot.safetensors" "--release-decoder /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4/decoder-nvfp4.safetensors" "--release-decoder /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors" "--fast-vae /w/open-h3-regenerate-2k/vae_fast/fast_h3_vae_noncausal_24l.safetensors" "--tae /w/auxiliary/tae/taeh3.safetensors"; do
  n=$(echo "$d" | md5sum | cut -c1-6); echo "--- $d"
  TAILN=6 clip rt1-$n /w/h3-bin vae-roundtrip --backend cuda --model-dir /w/h3-base --input /root/res/qad-te-bf16.y4m $d --skip-base
done
pack @PUT:res/c4.tgz@
