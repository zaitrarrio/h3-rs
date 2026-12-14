set -u
# publish: presigned single PUTs (every file < 5 GiB), add-only (keys checked absent when presigned)
pub() { r=$(curl -s -o /dev/null -w '%{http_code}' -X PUT --upload-file "$1" "$2"); echo "PUT $(basename $(dirname $1))/$(basename $1) $(stat -c %s $1) -> $r"; }
(cd /w/fasth3-text-encoder-nvfp4 && sha256sum $(find . -type f ! -name sha256.txt | sed 's#^./##' | sort) > /root/sha-fasth3-text-encoder-nvfp4.txt); cat /root/sha-fasth3-text-encoder-nvfp4.txt
(cd /w/fasth3-vae-decoder-nvfp4 && sha256sum $(find . -type f ! -name sha256.txt | sed 's#^./##' | sort) > /root/sha-fasth3-vae-decoder-nvfp4.txt); cat /root/sha-fasth3-vae-decoder-nvfp4.txt
pub /w/fasth3-text-encoder-nvfp4/text_encoder/chat_template.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/config.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/merges.txt '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/model-00001-of-00004.safetensors '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/model-00002-of-00004.safetensors '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/model-00003-of-00004.safetensors '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/model-00004-of-00004.safetensors '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/model.safetensors.index.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/preprocessor_config.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/tokenizer.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/tokenizer_config.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/video_preprocessor_config.json '<url>' &
pub /w/fasth3-text-encoder-nvfp4/text_encoder/vocab.json '<url>' &
echo 'exists, not written: weights/fasth3-vae-decoder-nvfp4/f01e6a23ac6066aa9eb622cf94b6259442e70ec2/vae_decoder_nvfp4/config.json'
pub /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4/decoder-nvfp4.safetensors '<url>' &
pub /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4_fast/config.json '<url>' &
pub /w/fasth3-vae-decoder-nvfp4/vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors '<url>' &
wait
pub /root/sha-fasth3-text-encoder-nvfp4.txt '<url>'
pub /root/sha-fasth3-vae-decoder-nvfp4.txt '<url>'
echo "publish done $(date -u)"
