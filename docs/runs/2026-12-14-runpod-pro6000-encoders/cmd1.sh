set -u
curl -sf -o /root/common.sh @GET:common.sh@; . /root/common.sh
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm,memory.total --format=csv,noheader
nproc; df -h / | tail -1; free -g | head -2; cat /etc/os-release | head -2
curl -sf -o /root/hf-plan.txt @GET:hf-plan.txt@ && curl -sf -o /root/hf-sha256.txt @GET:hf-sha256.txt@ && echo "hf inputs ok"
nohup setsid bash -c 'T0=$(date +%s); /w/weights plan /root/hf-plan.txt -j 16 --progress 60 > /root/hf.log 2>&1; echo "hf exit $? $(( $(date +%s) - T0 ))s" >> /root/hf.log; sha256sum -c /root/hf-sha256.txt > /root/hf-sha.log 2>&1; echo "sha exit $?" >> /root/hf-sha.log' > /dev/null 2>&1 &
mkdir -p /root/h3 /root/fv
curl -sf @GET:src-h3.tgz@ | tar xz -C /root/h3 && curl -sf @GET:src-fv.tgz@ | tar xz -C /root/fv && echo "sources ok"
. /root/fv/scripts/gpu/cuda-13.pins
ldconfig -p | grep -q "$CUDA_CUBLAS_SONAME" || { apt-get update -qq >/dev/null; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends --allow-downgrades "$CUDA_CUBLAS_PKG" >/dev/null; }
ldconfig -p | grep -E "libcublas|libnvrtc" | head; which cargo nvcc ffmpeg; cargo -V
T0=$(date +%s)
(cd /root/h3 && CARGO_TARGET_DIR=/root/t-h3 cargo build --release -p h3-cli --no-default-features --features wgpu,cuda-13 > /root/res/build-h3.log 2>&1; echo "h3 build exit $? $(( $(date +%s) - T0 )) s" >> /root/res/build-h3.log) &
(cd /root/fv && CARGO_TARGET_DIR=/root/t-fv cargo build --release --locked -p fastvideo-gpucheck --features cuda > /root/res/build-fv.log 2>&1; echo "fv build exit $? $(( $(date +%s) - T0 )) s" >> /root/res/build-fv.log) &
wait
tail -3 /root/res/build-h3.log /root/res/build-fv.log
ln -sfn /root/t-h3/release/h3 /w/h3-bin; ls -la /root/t-h3/release/h3 /root/t-fv/release/fv-gpucheck
/w/h3-bin --version
tail -2 /root/hf.log; cat /root/hf-sha.log 2>/dev/null
