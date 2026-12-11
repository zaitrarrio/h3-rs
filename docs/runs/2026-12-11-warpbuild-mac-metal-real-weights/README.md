# 2026-12-11: first real-weights Metal clip, on a virtual Mac

WarpBuild macOS runner `warp-macos-26-arm64-12x`: **Apple M2 Pro (Virtual)**,
a paravirtual GPU, macOS 26.6.2, 30 GB RAM. Developed and run on the fork
`advancedai-ai/h3-rs` (commits 7a6b8a7, f316518, 810c5e5, b22f5f2); the
`crates/h3-metal` part is ported here unchanged. Linux cannot run Metal, so
every number below comes from that VM. It is not Apple Silicon hardware:
the GPU is virtualised and the timings are not a speed claim for any real
Mac.

## The failure

The run's settings, as reported from the fork's run:

```
h3 generate --backend metal --variant h3-plug4 \
  --weights int4 --stream-blocks --ffn-chunk 4096 \
  --encoder stream --encoder-weights int8 \
  --tier 288p --frames 124 --seed 7
```

This made a grey clip with silent audio and no error. One dense attention dispatch,
`attention[85x56x1]` (56 heads, ~5.4k rows and keys, d 128), ran past the
VM's GPU watchdog (`kIOGPUCommandBufferCallbackErrorTimeout`). Metal then
dropped that command buffer and every one after it without reporting anything
to the host, so the run went on with outputs nobody wrote.

Running the scalar kernel in chunks of 1/100 of a call still hung the GPU
(`kIOGPUCommandBufferCallbackErrorHang`). `fw_attention` keeps per-thread
`qr[128]` / `acc[128]` arrays, and those live in memory, not registers.

## The fixes

1. Every committed command buffer is tracked and checked when it completes. A
   buffer whose status is `Error` panics with the NSError code and
   description; before, the run carried on.
2. That panic lists the kernels and grids the failed buffer held.
   `H3_METAL_BATCH=n` sets the dispatches per command buffer (default 64;
   `1` isolates a single dispatch).
3. An attention call is split into chunks of heads × row tiles, each in its
   own command buffer. `H3_METAL_ATTN_WORK` caps the query-key MACs per chunk
   (default 2^31, about 1/100 of a 288p call).
4. `fw_attention_sg` keeps everything in registers and is the new default.
   It runs one simdgroup per query row and 8 rows per 256-thread threadgroup.
   Each lane holds 4 head dims as a `float4`, scores are `simd_sum`
   reductions, the softmax is online, and K/V tiles sit in threadgroup memory.
   `H3_METAL_ATTN_V1=1` keeps the scalar `fw_attention`.

## Checks

| run | result |
|---|---|
| `h3 check --backend metal` | **205 / 205** |
| `H3_METAL_ATTN_WORK=1 h3 check --backend metal` (every attention call chunked) | **205 / 205** |

## Clip

Same command as above, with the fixes:

| stage | time |
|---|---|
| load | 223 s |
| prompt (streamed int8 encoder) | 94 s |
| steps | 214 / 192 / 191 / 190 s (denoise 788 s) |
| video decode | 330 s |
| audio decode | 2.7 s |
| total wall | 1447 s |
| peak footprint | 29.8 GB |

The result is a clean fox clip with audio. The landscape fox ghosts at 288p,
as it does on CUDA: 288p is below H3's trained tiers (CLAUDE.md, the 288p
note). That is a property of the canvas and has nothing to do with the
backend.

Auto still never picks Metal. The checks passed on a paravirtual GPU, not on
Apple Silicon hardware.
