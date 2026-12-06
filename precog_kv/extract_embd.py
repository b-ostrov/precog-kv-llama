"""Extract Main model's token_embd.weight [vocab, 2560] float16 directly from a local GGUF file.

This avoids redistributing Qwen3.8 base model weights on HuggingFace: users run
`precog-kv extract-embd --gguf /path/to/qwen3.8-flash-next.gguf --out token_embd_f16.npy`
once (~2 seconds).
"""
from __future__ import annotations

import struct
from pathlib import Path
import numpy as np


def extract_token_embd_from_gguf(gguf_path: str | Path, out_path: str | Path) -> Path:
    """Read token_embd.weight from a GGUF file (supports F16, BF16, F32, Q8_0, Q4_K, Q6_K via gguf package)."""
    gguf_path = Path(gguf_path).expanduser().resolve()
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from gguf import GGUFReader, dequantize
    except ImportError as exc:
        raise RuntimeError(
            "Install `gguf` (`pip install gguf`) to extract token_embd.weight from your local GGUF file."
        ) from exc

    reader = GGUFReader(str(gguf_path))
    target = None
    for t in reader.tensors:
        if t.name == "token_embd.weight":
            target = t
            break
    if target is None:
        raise ValueError(f"Tensor 'token_embd.weight' not found in {gguf_path}")

    arr = dequantize(target.data, target.tensor_type)
    arr = np.ascontiguousarray(arr, dtype=np.float16)
    np.save(out_path, arr)
    return out_path
