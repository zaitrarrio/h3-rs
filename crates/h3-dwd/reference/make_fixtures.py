# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tiny fixtures for h3-dwd, written by DWD UltraFrame's own reference code.

Runs the node pack's `SolH3DWDHead` (ComfyUI's `NonCausalViT3DDecoder` under
it) and `MiniMaxH3DWDNormOut` on a tiny random model, comfy_kitchen's INT8
ConvRot dequantization, and the pack's pi-Flow sigma presets, and writes
`tests/fixtures/dwd_tiny.safetensors` (weights under the adapter's names,
inputs, outputs) plus `dwd_sigmas.json`.

    python3 reference/make_fixtures.py COMFYUI_DIR DWD_PACK_DIR

COMFYUI_DIR: a ComfyUI checkout (comfy/ importable); DWD_PACK_DIR: a
checkout of Relic-Studios/comfyui-dwd-ultraframe. Run on the CPU; record the
versions printed at the end when regenerating.
"""
import json
import os
import sys

comfy_dir, pack_dir = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, comfy_dir)

import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import comfy.ops  # noqa: E402
from comfy.ldm.minimax import vae as minimax_vae  # noqa: E402

sys.path.insert(0, os.path.abspath(pack_dir))
from dwd_runtime import sol_h3  # noqa: E402
from dwd_runtime.minimax_h3_dwd import MiniMaxH3DWDNormOut  # noqa: E402

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)

# Tiny Sol geometry: 2 heads x 16 (dim 32), 2 layers (both parities), 4-token
# windows (odd layers shift by 2), native blocks of 5 latents, shift 2.
HEADS, DH, LAYERS, WINDOW, REGS = 2, 16, 2, 4, 4
defaults = list(minimax_vae.NonCausalViT3DDecoder.__init__.__defaults__)
names = minimax_vae.NonCausalViT3DDecoder.__init__.__code__.co_varnames[1:]
over = {"heads": HEADS, "dim_head": DH, "window": WINDOW, "num_register_tokens": REGS}
first = len(names[: minimax_vae.NonCausalViT3DDecoder.__init__.__code__.co_argcount - 1]) - len(defaults)
for k, v in over.items():
    defaults[names.index(k) - first] = v
minimax_vae.NonCausalViT3DDecoder.__init__.__defaults__ = tuple(defaults)

HIDDEN, TDIM = 24, 8  # DiT width and AdaLN rank of the tiny host model
EPS_NORM = 1e-5
ops = comfy.ops.disable_weight_init
head = sol_h3.SolH3DWDHead(HIDDEN, (32, 32), LAYERS, operations=ops)
norm = MiniMaxH3DWDNormOut(HIDDEN, TDIM, EPS_NORM, operations=ops)
with torch.no_grad():
    for name, p in list(head.named_parameters()) + list(norm.named_parameters()):
        if name.endswith(("norm1.weight", "norm2.weight", "norm_out.weight")):
            p.copy_(1 + 0.1 * torch.randn_like(p))
        elif name.endswith(("scale1", "scale2")):
            p.copy_(0.5 + 0.1 * torch.randn_like(p))
        elif p.ndim >= 2 and "register" not in name:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
        else:
            p.copy_(0.1 * torch.randn_like(p))

t, h, w = 7, 2, 3  # DiT token grid: two native blocks (5 + 2 latents)
feats = torch.randn(t * h * w, HIDDEN)
t_emb = torch.randn(1, TDIM)
with torch.no_grad():
    normed = norm(feats.clone(), t_emb, 0)
    x, geo, shape = head.expand(normed[None].clone(), (t, h, w))
    expanded = x.clone()
    pixels = head.refine(x, geo, shape)[0]  # (F, 3, H, W) in [-1, 1]
image = pixels.add(1).mul(0.5)  # MiniMaxH3DWD.decode's [0, 1]

tensors = {}
for name, p in head.state_dict().items():
    tensors["dwd_pixel_refiner." + name] = p.contiguous()
for name, p in norm.state_dict().items():
    tensors["dwd_norm_out." + name] = p.contiguous()
tensors.update({
    "in.features": feats,
    "in.t_emb": t_emb[0],
    "out.normed": normed,
    # Sol tokens in the decoder's block-major rows, global rows included.
    "out.expanded": expanded,
    "out.rows": torch.tensor([r for pair in geo["rows"] for r in pair], dtype=torch.float32),
    "out.image": image.contiguous(),
})

# INT8 ConvRot (comfy_kitchen's eager reference): W = (q * scale) @ H per 256 columns.
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight  # noqa: E402

q = torch.randint(-127, 128, (6, 512), dtype=torch.int8)
s = torch.rand(6, 1) * 0.01 + 1e-3
tensors["convrot.q"] = q.float()
tensors["convrot.scale"] = s
tensors["convrot.w"] = dequantize_int8_convrot_weight(q, s, 256).float().contiguous()

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "..", "tests", "fixtures")
os.makedirs(out, exist_ok=True)
save_file(tensors, os.path.join(out, "dwd_tiny.safetensors"),
          metadata={"heads": str(HEADS), "head_dim": str(DH), "layers": str(LAYERS),
                    "window": str(WINDOW), "registers": str(REGS), "hidden": str(HIDDEN),
                    "t_dim": str(TDIM), "eps": str(EPS_NORM), "grid": f"{t},{h},{w}"})

# pi-Flow sigmas of every mode (the pack's analytic form: shift 12 on raw t).
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "dwd_pack", os.path.join(pack_dir, "__init__.py"), submodule_search_locations=[pack_dir])
pkg = importlib.util.module_from_spec(spec)
sys.modules["dwd_pack"] = pkg
spec.loader.exec_module(pkg)
pack_nodes = sys.modules["dwd_pack.nodes"]

sig = {}
for name, m in pack_nodes.MODE_PRESETS.items():
    sig[name] = {**m, "sigmas": pack_nodes._compute_piflow_sigmas(
        None, m["steps"], m["min_raw_t"], m["max_raw_t"], m["final_step_size_scale"]).tolist()}
with open(os.path.join(out, "dwd_sigmas.json"), "w") as f:
    json.dump(sig, f, indent=1)

import comfy_kitchen  # noqa: E402
print("torch", torch.__version__, "comfy_kitchen", getattr(comfy_kitchen, "__version__", "?"))
print("pixels", tuple(image.shape), "expanded", tuple(expanded.shape), "rows", geo["rows"])
