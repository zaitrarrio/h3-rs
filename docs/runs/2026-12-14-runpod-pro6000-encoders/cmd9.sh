set -u
. /root/common.sh
# read back every published object from R2 and hash it
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/sha256.txt") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/chat_template.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/merges.txt") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/model-00001-of-00004.safetensors") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/model-00002-of-00004.safetensors") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/model-00003-of-00004.safetensors") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/model-00004-of-00004.safetensors") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/model.safetensors.index.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/preprocessor_config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/tokenizer.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/tokenizer_config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/video_preprocessor_config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-text-encoder-nvfp4/a0dc05a76acdba7733c196b67b424889b6a2272b/text_encoder/vocab.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/sha256.txt") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/vae_decoder_nvfp4/config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/vae_decoder_nvfp4/decoder-nvfp4.safetensors") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/vae_decoder_nvfp4_fast/config.json") &
(h=$(curl -sf '<url>' | sha256sum | cut -c1-64); echo "$h  weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors") &
wait
mkdir -p /root/fvj && for n in taeh3 official; do cp /root/fvout/$n/benchmark.json /root/fvj/$n-benchmark.json; cp /root/fvout/$n/gc/h3.json /root/fvj/$n-h3.json; done; (cd /root/fvj && tar czf /root/fvj.tgz *); up /root/fvj.tgz @PUT:res/fvj.tgz@; echo fvj ok
pack @PUT:res/c9.tgz@
echo "end $(date -u)"
terminate
