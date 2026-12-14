set -u
. /root/common.sh
sha256sum /w/fasth3-trim-8step/vae/diffusion_pytorch_model.safetensors /w/fasth3-trim-8step/vae/config.json
echo "end $(date -u)"
terminate
