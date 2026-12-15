#!/usr/bin/env python3
"""Build a 38-layer `attn.wo_b` FP8 abliteration overlay safetensors for DeepSeek-V4.1-Flash.

Supports:
  - Native 1214 refusal directions from `collect_ds41_refusal_dirs.py` (`--dirs ...`)
  - Rank-1 (`I - alpha * r r^T`) OR orthonormalized Rank-2 (`I - alpha1 * r1 r1^T - alpha2 * r2 r2^T`)
  - Optional gentle tail tapering on DSpark target layers (`L37..39`)
  - Exact FP8 E4M3FN re-quantization under either frozen base UE8M0 `[32, 32]` block scales
    or dynamically updated UE8M0 block scales (`--update-scales`, supported by XFlare `deepseek41.py`).
  - Zero GPU required; pure CPU numpy (~15s for 38 layers, low RAM with POSIX_FADV_DONTNEED).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path
import numpy as np


def build_fp8_luts():
    lut_e4m3 = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut_e4m3[b] = np.nan
        elif exp == 0:
            lut_e4m3[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut_e4m3[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    lut_e8m0 = np.array([np.nan if b == 255 else (2.0 ** (b - 127)) for b in range(256)], dtype=np.float32)

    # Sorted positive E4M3FN representable values (codes 0..126) for exact nearest-even quantization
    pos_vals = lut_e4m3[:127].copy()  # strictly increasing from 0.0 to 448.0
    pos_mids = 0.5 * (pos_vals[:-1] + pos_vals[1:])  # 126 midpoints
    return lut_e4m3, lut_e8m0, pos_vals, pos_mids


def quantize_e4m3fn_exact(x: np.ndarray, pos_mids: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest FP8 E4M3FN encoding returning uint8 codes."""
    sign_bit = (x < 0).astype(np.uint8) << 7
    ax = np.abs(x)
    # Clip to max finite E4M3FN (448.0)
    np.minimum(ax, 448.0, out=ax)
    mag_code = np.searchsorted(pos_mids, ax, side="left").astype(np.uint8)
    return sign_bit | mag_code


def read_st_raw(path: Path, key: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        lo, hi = hdr[key]["data_offsets"]
        f.seek(8 + n + lo)
        buf = f.read(hi - lo)
        try:
            os.posix_fadvise(f.fileno(), 8 + n + lo, hi - lo, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return buf, hdr[key]["dtype"], hdr[key]["shape"]


def write_safetensors(path: Path, tensors: dict[str, tuple[bytes, str, list[int]]], metadata: dict[str, str]):
    header = {"__metadata__": metadata}
    offset = 0
    ordered_keys = sorted(tensors.keys())
    for k in ordered_keys:
        raw, dtype, shape = tensors[k]
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with spaces per safetensors spec
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for k in ordered_keys:
            f.write(tensors[k][0])
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Official checkpoint directory (e.g. DeepSeek-V4.1-Flash-1214)")
    ap.add_argument("--dirs", required=True, help="Refusal directions .npz from collect_ds41_refusal_dirs.py")
    ap.add_argument("--space", choices=("res", "attn"), default="res")
    ap.add_argument("--mode", choices=("rank1_combined", "rank1_pooled", "rank1_safety", "rank2"), default="rank2")
    ap.add_argument("--alpha", type=float, default=1.8, help="Primary abliteration strength (e.g. 1.5..2.5)")
    ap.add_argument("--alpha2", type=float, default=1.5, help="Secondary orthogonal direction strength for rank2")
    ap.add_argument("--dspark-tail-scale", type=float, default=0.75, help="Multiplier on L37..39 to protect DSpark acceptance")
    ap.add_argument("--layer-start", type=int, default=2)
    ap.add_argument("--layer-end", type=int, default=39)
    ap.add_argument("--update-scales", action="store_true", help="Recompute UE8M0 block scales where blocks exceed 448.0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    model_dir = Path(args.model)
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    dirs = np.load(args.dirs)
    lut_e4m3, lut_e8m0, _, pos_mids = build_fp8_luts()

    tensors_out: dict[str, tuple[bytes, str, list[int]]] = {}
    stats = []
    for L in range(args.layer_start, args.layer_end + 1):
        kw = f"layers.{L}.attn.wo_b.weight"
        ks = f"layers.{L}.attn.wo_b.scale"
        w_raw, w_dt, w_sh = read_st_raw(model_dir / wmap[kw], kw)
        s_raw, s_dt, s_sh = read_st_raw(model_dir / wmap[ks], ks)
        assert w_dt == "F8_E4M3" and w_sh == [5120, 8192]
        assert s_dt == "F8_E8M0" and s_sh == [160, 256]

        s_u8 = np.frombuffer(s_raw, dtype=np.uint8).copy()
        s_f32 = lut_e8m0[s_u8].reshape(160, 1, 256, 1)
        W = (lut_e4m3[np.frombuffer(w_raw, dtype=np.uint8)].reshape(160, 32, 256, 32) * s_f32).reshape(5120, 8192)

        tail_mul = args.dspark_tail_scale if L >= 37 else 1.0
        a1 = args.alpha * tail_mul
        a2 = args.alpha2 * tail_mul

        if args.mode == "rank1_combined":
            r1 = dirs[f"{args.space}_r_combined"][L].astype(np.float32)
            W_new = W - a1 * np.outer(r1, r1 @ W)
        elif args.mode == "rank1_pooled":
            r1 = dirs[f"{args.space}_r_pooled"][L].astype(np.float32)
            W_new = W - a1 * np.outer(r1, r1 @ W)
        elif args.mode == "rank1_safety":
            r1 = dirs[f"{args.space}_r_safety"][L].astype(np.float32)
            W_new = W - a1 * np.outer(r1, r1 @ W)
        elif args.mode == "rank2":
            r1 = dirs[f"{args.space}_r_safety"][L].astype(np.float32)
            r2 = dirs[f"{args.space}_r_orth2"][L].astype(np.float32)
            # Keep r2 scale proportional to independent component (avoids over-ablating when r1 ~ r_zhpol)
            W_new = W - a1 * np.outer(r1, r1 @ W) - a2 * np.outer(r2, r2 @ W)

        W_blk = W_new.reshape(160, 32, 256, 32)
        s_new_u8 = s_u8.reshape(160, 256).copy()
        scaled = W_blk / s_f32
        overflow_mask = np.abs(scaled).max(axis=(1, 3)) > 448.0
        n_overflow_blk = int(overflow_mask.sum())
        if args.update_scales and n_overflow_blk > 0:
            # Bump UE8M0 exponent by +1 (2x) ONLY on blocks exceeding 448.0
            s_new_u8[overflow_mask] = np.minimum(s_new_u8[overflow_mask].astype(np.int32) + 1, 254).astype(np.uint8)
            s_f32_new = lut_e8m0[s_new_u8].reshape(160, 1, 256, 1)
            scaled = W_blk / s_f32_new
        else:
            s_f32_new = s_f32

        q_u8 = quantize_e4m3fn_exact(scaled.reshape(-1), pos_mids)
        W_q = (lut_e4m3[q_u8].reshape(160, 32, 256, 32) * s_f32_new).reshape(5120, 8192)
        rel_l2 = float(np.linalg.norm((W_q - W).astype(np.float64)) / (np.linalg.norm(W.astype(np.float64)) + 1e-30))
        q_err = float(np.linalg.norm((W_q - W_new).astype(np.float64)) / (np.linalg.norm((W_new - W).astype(np.float64)) + 1e-30))
        tensors_out[kw] = (q_u8.tobytes(), "F8_E4M3", [5120, 8192])
        if args.update_scales:
            tensors_out[ks] = (s_new_u8.tobytes(), "F8_E8M0", [160, 256])
        stats.append((L, rel_l2, q_err, n_overflow_blk))

    meta = {
        "format": "pt",
        "source_model": model_dir.name,
        "space": args.space,
        "mode": args.mode,
        "alpha": str(args.alpha),
        "alpha2": str(args.alpha2),
        "dspark_tail_scale": str(args.dspark_tail_scale),
        "layers": f"{args.layer_start}..{args.layer_end}",
        "updated_scales": str(bool(args.update_scales)),
    }
    out_p = Path(args.out)
    write_safetensors(out_p, tensors_out, meta)
    h = hashlib.sha256()
    with open(out_p, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    rel_vals = [x[1] * 100 for x in stats]
    ov_blks = sum(x[3] for x in stats)
    print(
        f"Built {out_p} ({out_p.stat().st_size / (1<<30):.3f} GiB, {len(tensors_out)} tensors) "
        f"in {time.monotonic()-t0:.1f}s | rel_l2={min(rel_vals):.2f}%..{max(rel_vals):.2f}% "
        f"overflow_blks={ov_blks} sha256={h.hexdigest()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
