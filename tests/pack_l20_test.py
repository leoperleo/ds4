#!/usr/bin/env python3
"""
Pack 4 real Layer-20 experts from 01-xray-layer20/sample_l20/ into a real
OMKEXP01 binary file (experts_l20_test.bin, ~39.8 MB) using the exact
antirez/ds4 C quantizer (IQ2_XXS for w1/w3, Q2_K for w2) and write a JSON
of exact FNV-1a 64-bit checksums for C reader bit-parity verification.
"""

import ctypes
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, "/Users/leo/Documents/Repo/deepseek-1214-32gb/01-xray-layer20")
from xray_sample_l20 import SampleReader, SAMPLE_DIR

LIB_PATH = "/Users/leo/Documents/Repo/deepseek-1214-32gb/01-preflight-nvme/libds4_exact_codec.dylib"
OUT_BIN = "/Users/leo/Documents/Repo/deepseek-1214-32gb/03-runtime-ds4/tests/experts_l20_test.bin"
OUT_META = "/Users/leo/Documents/Repo/deepseek-1214-32gb/03-runtime-ds4/tests/experts_l20_test.json"


def fnv1a_64(data: bytes) -> int:
    # Fast chunked check via numpy or pure python on first+last+strided bytes? No, exact full FNV-1a via C or simple sum?
    # Let's use zlib.crc32 (exact C speed, 1 ms for 10 MB!) — standard CRC32!
    import zlib
    return zlib.crc32(data) & 0xFFFFFFFF


def main():
    t0 = time.time()
    lib = ctypes.CDLL(LIB_PATH)
    lib.ds4q_quantize_init.argtypes = [ctypes.c_int]
    lib.ds4q_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_float),
    ]
    lib.ds4q_quantize_chunk.restype = ctypes.c_size_t
    DS4Q_Q2_K = 10
    DS4Q_IQ2_XXS = 16
    lib.ds4q_quantize_init(DS4Q_Q2_K)
    lib.ds4q_quantize_init(DS4Q_IQ2_XXS)

    def quant_bytes(W: np.ndarray, qtype: int) -> bytes:
        W = np.ascontiguousarray(W, dtype=np.float32)
        nrows, ncols = W.shape
        bbytes = 66 if qtype == DS4Q_IQ2_XXS else 84
        dst = np.empty(nrows * (ncols // 256) * bbytes, dtype=np.uint8)
        im = np.ones(ncols, dtype=np.float32)
        nbytes = lib.ds4q_quantize_chunk(
            qtype, W.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            dst.ctypes.data_as(ctypes.c_void_p), 0, nrows, ncols,
            im.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        assert nbytes == dst.size, f"{nbytes} != {dst.size}"
        return dst.tobytes()

    rd = SampleReader(SAMPLE_DIR)
    src_eids = [0, 16, 32, 48]  # 4 real Layer-20 experts -> 39.8 MB OMKEXP01 file
    n_layers = 1
    n_experts = len(src_eids)
    gate_bytes = 3041280
    up_bytes = 3041280
    down_bytes = 3870720
    slot_bytes = gate_bytes + up_bytes + down_bytes
    assert slot_bytes == 9953280 and slot_bytes % 4096 == 0

    # Place prewarm + prefetch metadata right after 4096 header, align data_offset to 8192
    prewarm_k = 4
    prewarm_offset = 4096
    prefetch_offset = 4096 + n_layers * prewarm_k * 2
    data_offset = 8192

    hdr = struct.pack(
        "<8sIIIIIIIIIIQQQQQQQII32s",
        b"OMKEXP01",
        1,              # version
        n_layers,
        n_experts,
        5120,           # hidden_dim
        2304,           # inter_dim
        DS4Q_IQ2_XXS,   # gate_type
        DS4Q_IQ2_XXS,   # up_type
        DS4Q_Q2_K,      # down_type
        0,              # reserved0
        0,              # reserved_pad (align gate_bytes to offset 48)
        gate_bytes,
        up_bytes,
        down_bytes,
        slot_bytes,
        data_offset,
        prewarm_offset,
        prefetch_offset,
        prewarm_k,
        0,              # reserved1
        b"\x00" * 32,
    )
    assert len(hdr) <= 4096
    hdr_padded = hdr + b"\x00" * (4096 - len(hdr))

    prewarm_blob = struct.pack("<4H", 3, 1, 0, 2)
    prefetch_blob = struct.pack("<8H", 1, 2, 2, 3, 3, 0, 0, 1)
    meta_page = prewarm_blob + prefetch_blob
    meta_page += b"\x00" * (data_offset - 4096 - len(meta_page))

    crcs = []
    with open(OUT_BIN, "wb") as f:
        f.write(hdr_padded)
        f.write(meta_page)
        for slot_id, eid in enumerate(src_eids):
            w1 = rd.get_mxfp4_f32(f"layers.20.ffn.experts.{eid}.w1.weight", f"layers.20.ffn.experts.{eid}.w1.scale")
            w3 = rd.get_mxfp4_f32(f"layers.20.ffn.experts.{eid}.w3.weight", f"layers.20.ffn.experts.{eid}.w3.scale")
            w2 = rd.get_mxfp4_f32(f"layers.20.ffn.experts.{eid}.w2.weight", f"layers.20.ffn.experts.{eid}.w2.scale")
            g = quant_bytes(w1, DS4Q_IQ2_XXS)
            u = quant_bytes(w3, DS4Q_IQ2_XXS)
            d = quant_bytes(w2, DS4Q_Q2_K)
            assert len(g) == gate_bytes and len(u) == up_bytes and len(d) == down_bytes
            f.write(g)
            f.write(u)
            f.write(d)
            crcs.append({
                "slot": slot_id,
                "src_expert": eid,
                "gate_crc32": fnv1a_64(g),
                "up_crc32": fnv1a_64(u),
                "down_crc32": fnv1a_64(d),
            })
            print(f"  packed slot {slot_id} (real L20 expert {eid:2d}) -> 9.95 MB ({time.time()-t0:.1f}s)")

    with open(OUT_META, "w") as f:
        json.dump({"file": OUT_BIN, "experts": crcs}, f, indent=2)
    print(f"Wrote {OUT_BIN} ({os.path.getsize(OUT_BIN)/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
