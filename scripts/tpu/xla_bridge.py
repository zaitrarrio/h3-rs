#!/usr/bin/env python3
"""A stand-in PJRT runtime for machines without a PJRT plugin.

h3-tpu emits StableHLO and runs it through the PJRT C API (libtpu.so on a
TPU VM). Where no plugin exists (a laptop, the agent sandbox), this script
runs the *same programs* on jaxlib's XLA CPU client instead, so
`h3 check --backend tpu` and the conformance suite exercise every lowering:

    pip install jax
    H3_TPU_BRIDGE="python3 scripts/tpu/xla_bridge.py" cargo test -p h3-tpu

It is a test double for the device, not a serving path: only the thin PJRT
call layer differs from the real thing. Protocol (little-endian, on
stdin / stdout; see crates/h3-tpu/src/bridge.rs):

    N                                  -> str            platform name
    C u32 len, text                    -> u32 exe        compile
    P u8 el, u64 n, bytes              -> u32 buf        host -> device (1-D)
    Q u8 el, u32 rows, u32 cols, bytes -> u32 buf        host -> device (2-D)
    X u32 exe, u32 n, (u32 buf, u8 copy)*n -> u32 m, u32*m   execute
    G u32 buf                          -> u64 n, bytes   device -> host
    F u32 buf                          (no reply)        free

Every reply starts with a status byte: 0, or 1 followed by `u32 len, message`.
"""
import struct
import sys

import numpy as np
import jax

jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp
from jax._src import xla_bridge
from jaxlib import _jax

ELS = {0: np.float32, 1: jnp.bfloat16, 2: np.int32}


def main():
    backend = xla_bridge.get_backend("cpu")
    devices = _jax.DeviceList(tuple(backend.local_devices()[:1]))
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    exes, bufs = {}, {}
    next_id = [1]

    def new_id():
        next_id[0] += 1
        return next_id[0]

    def read(n):
        b = inp.read(n)
        if len(b) != n:
            sys.exit(0)
        return b

    def u32():
        return struct.unpack("<I", read(4))[0]

    def ok(payload=b""):
        out.write(b"\x00" + payload)
        out.flush()

    def fail(e):
        m = str(e).encode()
        out.write(b"\x01" + struct.pack("<I", len(m)) + m)
        out.flush()

    while True:
        op = inp.read(1)
        if not op:
            return
        try:
            if op == b"N":
                name = f"xla-bridge:{backend.platform} (jax {jax.__version__})".encode()
                ok(struct.pack("<I", len(name)) + name)
            elif op == b"C":
                text = read(u32()).decode()
                try:
                    exe = backend.compile_and_load(text, devices, _jax.CompileOptions())
                except Exception as e:  # noqa: BLE001 - reported to the caller
                    fail(e)
                    continue
                i = new_id()
                exes[i] = exe
                ok(struct.pack("<I", i))
            elif op in (b"P", b"Q"):
                el = ELS[read(1)[0]]
                if op == b"P":
                    (n,) = struct.unpack("<Q", read(8))
                    shape = (n,)
                else:
                    shape = (u32(), u32())
                    n = shape[0] * shape[1]
                data = read(n * np.dtype(el).itemsize)
                i = new_id()
                bufs[i] = jnp.asarray(np.frombuffer(data, dtype=el).reshape(shape))
                ok(struct.pack("<I", i))
            elif op == b"X":
                exe, n = exes[u32()], u32()
                args = []
                for _ in range(n):
                    b, copy = u32(), read(1)[0]
                    a = bufs[b]
                    # A program argument marked as a donor consumes whatever it
                    # is given; a caller that still needs the buffer asks for a
                    # copy (PJRT's non_donatable_input_indices).
                    args.append(jnp.array(a, copy=True) if copy else a)
                try:
                    res = exe.execute(args)
                except Exception as e:  # noqa: BLE001
                    fail(e)
                    continue
                ids = []
                for r in res:
                    i = new_id()
                    bufs[i] = r
                    ids.append(i)
                ok(struct.pack(f"<I{len(ids)}I", len(ids), *ids))
            elif op == b"G":
                a = np.asarray(bufs[u32()])
                raw = a.tobytes()
                ok(struct.pack("<Q", len(raw)) + raw)
            elif op == b"F":
                bufs.pop(u32(), None)
            else:
                fail(f"unknown request {op!r}")
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            fail(e)


if __name__ == "__main__":
    main()
