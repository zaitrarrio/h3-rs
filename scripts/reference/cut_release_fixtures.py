#!/usr/bin/env python3
"""Cut the `h3-core/tests/fixtures/fastvideo-encoders` fixtures from the
published files by HTTP range requests (no download of whole shards):

* the NVFP4 text encoder (FastVideo/FastH3-QAD-v2 a0dc05a `text_encoder/`,
  the same bytes in every FastH3 quantized release) against the bf16
  MiniMaxAI/MiniMax-H3 42ed227 `text_encoder/` it was quantized from: the
  first 128x4 scale tile (rows 0-127, columns 0-63) of layer 0's q_proj and
  down_proj;
* the INT8 ConvRot LynnReal VAE decoder (FastVideo/FastVideo-FastH3-Trim-8-Step
  9edcb65 `vae/minimax_h3_video_vae_int8_convrot.safetensors`) against the
  f16 LynnReal decoder beside it: block 0's fused per-head `to_qkv` (head 0's
  q / k / v rows 0-7 and head 1's q rows 0-7) and block 3's `ff.w1` (rows 0-7
  of each half), columns 0-255 (one rotation group);
* the NVFP4 VAE decoders (FastVideo/FastH3-Omni-NVFP4-QAD f01e6a2
  `vae_decoder_nvfp4{,_fast}/decoder-nvfp4.safetensors`): the first scale tile
  of the 36-block decoder's block 0 to_q against MiniMax-H3's block 0 to_q
  (f32), and of the 8-block decoder's block 1 to_k against LynnReal's block 4
  (the student was cut from LynnReal's 26 blocks, evenly spaced).

Usage: python3 cut_release_fixtures.py OUT_DIR
"""
import json, struct, sys, urllib.request
from pathlib import Path

HF = "https://huggingface.co"
QAD = f"{HF}/FastVideo/FastH3-QAD-v2/resolve/a0dc05a76acdba7733c196b67b424889b6a2272b"
BASE = f"{HF}/MiniMaxAI/MiniMax-H3/resolve/42ed227ee7df40d41602854ae760620d6eb651fe"
TRIM = f"{HF}/FastVideo/FastVideo-FastH3-Trim-8-Step/resolve/9edcb6511d5ff8dd1579e8eec8afee77e098b8d8"
OMNI = f"{HF}/FastVideo/FastH3-Omni-NVFP4-QAD/resolve/f01e6a23ac6066aa9eb622cf94b6259442e70ec2"
_hdr = {}


def get(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
    return urllib.request.urlopen(req).read()


def header(url):
    if url not in _hdr:
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        _hdr[url] = (n, json.loads(get(url, 8, 8 + n - 1)))
    return _hdr[url]


SIZE = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}


def cut(url, name, rows, c0, nc):
    """Rows `rows` (a list), columns [c0, c0 + nc) of a 2-D tensor (bytes as stored)."""
    n, h = header(url)
    t = h[name]
    cols = t["shape"][1] if len(t["shape"]) > 1 else 1
    sz = SIZE[t["dtype"]]
    base = 8 + n + t["data_offsets"][0]
    out = b""
    for r in rows:
        a = base + (r * cols + c0) * sz
        out += get(url, a, a + nc * sz - 1)
    return out


def head(url, name, nbytes):
    n, h = header(url)
    a = 8 + n + h[name]["data_offsets"][0]
    return get(url, a, a + nbytes - 1)


def shard(index_url, key):
    return json.loads(urllib.request.urlopen(index_url).read())["weight_map"][key]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w = lambda name, b: (out / name).write_bytes(b)
    r128 = list(range(128))
    # NVFP4 text encoder: the [128 rows, 64 columns] tile.
    for lin in ("self_attn.q_proj", "mlp.down_proj"):
        k = f"model.language_model.layers.0.{lin}"
        nv = f"{QAD}/text_encoder/" + shard(f"{QAD}/text_encoder/model.safetensors.index.json", k + ".weight_packed")
        bf = f"{BASE}/text_encoder/" + shard(f"{BASE}/text_encoder/model.safetensors.index.json", k + ".weight")
        stem = f"te.l0.{lin.split('.')[1]}"
        w(f"{stem}.packed", cut(nv, k + ".weight_packed", r128, 0, 32))
        w(f"{stem}.scale", head(nv, k + ".weight_scale", 512))
        w(f"{stem}.gsf.f32", head(nv, k + ".weight_global_scale", 4))
        w(f"{stem}.bf16", cut(bf, k + ".weight", r128, 0, 64))
    # INT8 ConvRot LynnReal decoder.
    i8 = f"{TRIM}/vae/minimax_h3_video_vae_int8_convrot.safetensors"
    f16 = f"{TRIM}/vae/diffusion_pytorch_model.safetensors"
    p = "decoder.transformer_blocks.0.attn.to_qkv"
    rows = [r for blk in (0, 64, 128, 192) for r in range(blk, blk + 8)]
    w("vae-i8.b0.qkv.i8", cut(i8, p + ".weight", rows, 0, 256))
    w("vae-i8.b0.qkv.scale.f32", cut(i8, p + ".weight_scale", rows, 0, 1))
    w("vae-i8.b0.qkv.marker", head(i8, p + ".comfy_quant", 72))
    q = "decoder.transformer_blocks.0.attn"
    w("vae-i8.b0.qkv.f16",
      cut(f16, q + ".to_q.weight", range(8), 0, 256) + cut(f16, q + ".to_k.weight", range(8), 0, 256)
      + cut(f16, q + ".to_v.weight", range(8), 0, 256) + cut(f16, q + ".to_q.weight", range(64, 72), 0, 256))
    p = "decoder.transformer_blocks.3.ff.w1"
    rows = list(range(8)) + list(range(8192, 8200))
    w("vae-i8.b3.w1.i8", cut(i8, p + ".weight", rows, 0, 256))
    w("vae-i8.b3.w1.scale.f32", cut(i8, p + ".weight_scale", rows, 0, 1))
    q = "decoder.transformer_blocks.3.ff.net.0.proj.weight"
    w("vae-i8.b3.w1.f16", cut(f16, q, range(8192, 8200), 0, 256) + cut(f16, q, range(8), 0, 256))
    # NVFP4 VAE decoders.
    for stem, url, k, src, sk in (
        ("dec-nv36.b0.to_q", f"{OMNI}/vae_decoder_nvfp4/decoder-nvfp4.safetensors",
         "decoder.transformer_blocks.0.attn.to_q", None, "decoder.transformer_blocks.0.attn.to_q.weight"),
        ("dec-nv8.b1.to_k", f"{OMNI}/vae_decoder_nvfp4_fast/decoder-nvfp4.safetensors",
         "decoder.transformer_blocks.1.attn.to_k", f16, "decoder.transformer_blocks.4.attn.to_k.weight"),
    ):
        if src is None:
            src = f"{BASE}/vae/" + shard(f"{BASE}/vae/diffusion_pytorch_model.safetensors.index.json", sk)
        w(f"{stem}.packed", cut(url, k + ".packed_weight", r128, 0, 32))
        w(f"{stem}.scale", head(url, k + ".weight_inv_scale", 512))
        w(f"{stem}.gsf.f32", head(url, k + ".weight_global_sf", 4))
        dt = header(src)[1][sk]["dtype"].lower()
        w(f"{stem}.src.{dt}", cut(src, sk, r128, 0, 64))


if __name__ == "__main__":
    main(sys.argv[1])
