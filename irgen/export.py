"""WAV export with optional TPDF dither."""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf

_BITS = {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def write_wav(path, ir, fs, fmt="PCM_24", dither=True, seed=0):
    x = np.asarray(ir, dtype=np.float64)
    if fmt in _BITS and dither and _BITS[fmt] < 32:
        lsb = 2.0 ** -(_BITS[fmt] - 1)
        rng = np.random.default_rng(seed)
        x = x + (rng.random(x.shape) - rng.random(x.shape)) * lsb
    if fmt in _BITS:
        x = np.clip(x, -1.0, 1.0 - 2.0 ** -(_BITS[fmt] - 1))
    sf.write(path, x, fs, subtype=fmt)


def clear_outputs(outdir, base):
    """Remove the WAVs a previous render of `base` wrote in `outdir` (exactly <base>.wav,
    <base>_<N>ch.wav and <base>_channels/), so a re-render with another export layout
    doesn't leave stale files next to the new ones."""
    import os
    import re
    import shutil
    if not os.path.isdir(outdir):
        return
    pat = re.compile(re.escape(base) + r"(_\d+ch)?\.wav")
    for fn in os.listdir(outdir):
        if pat.fullmatch(fn):
            os.remove(os.path.join(outdir, fn))
    shutil.rmtree(os.path.join(outdir, f"{base}_channels"), ignore_errors=True)


def write_multichannel(outdir, base, ir, fs, export="interleaved", fmt="PCM_24", dither=True, seed=0):
    """Write a mono or (C, n) IR the way the standard engine does: mono -> <base>.wav;
    multichannel -> <base>_<C>ch.wav (interleaved) and/or <base>_channels/<base>_chNN.wav
    (separate). Returns the list of written paths (interleaved first)."""
    import os
    clear_outputs(outdir, base)
    files = []
    if ir.ndim == 1 or ir.shape[0] == 1:
        p = os.path.join(outdir, f"{base}.wav")
        write_wav(p, ir if ir.ndim == 1 else ir[0], fs, fmt, dither, seed)
        return [p]
    if export not in ("interleaved", "separate", "both"):
        raise ValueError("export must be interleaved | separate | both")
    if export in ("interleaved", "both"):
        p = os.path.join(outdir, f"{base}_{ir.shape[0]}ch.wav")
        write_wav(p, ir.T, fs, fmt, dither, seed)
        files.append(p)
    if export in ("separate", "both"):
        sub = os.path.join(outdir, f"{base}_channels")
        os.makedirs(sub, exist_ok=True)
        for ch in range(ir.shape[0]):
            p = os.path.join(sub, f"{base}_ch{ch + 1:02d}.wav")
            write_wav(p, ir[ch], fs, fmt, dither, seed + ch)
            files.append(p)
    return files


def write_json(path, obj):
    def conv(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(str(type(o)))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=conv)
