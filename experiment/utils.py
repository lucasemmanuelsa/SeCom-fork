# Copyright (c) 2024 Microsoft
# Licensed under The MIT License [see LICENSE for details]

import json
import os
import resource
import sys

# Ensure parent repo root is importable when running scripts directly from experiment/
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from secom.utils import LocalLLM, OpenAILLM  # noqa: E402, F401


def load_data(load_path: str):
    ext = os.path.splitext(os.path.basename(load_path))[1]
    if ext == ".jsonl":
        data = []
        with open(load_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    if ext == ".json":
        with open(load_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())
        return data
    raise NotImplementedError(f"Unsupported file extension: {ext}")


def save_jsonl(records, save_path: str):
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        for item in records:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def save_json(obj, save_path: str):
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def get_resource_usage():
    """Return peak CPU RAM (MB) and peak GPU VRAM (MB) for the current process."""
    # On Linux, ru_maxrss is in kilobytes
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_vram_mb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except Exception:
        pass
    return {
        "peak_ram_mb": round(peak_ram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
