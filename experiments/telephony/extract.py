"""Strict MMS-300M loading and paired feature extraction with a resumable cache."""
from hashlib import sha256

import numpy as np

from .generate_protocols import make_views

CHECKPOINT_SHA256 = "9bd5d9785bf72f91dfca8508651354946c4b307921cb358505e1b94035102224"


def file_hash(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(checkpoint, device):
    if file_hash(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Expected the pinned NII MMS-300M AntiDeepfake safetensors checkpoint")
    import torch
    from safetensors.torch import load_file
    from models.W2V import Model

    model = Model("mms_300m")
    model.load_state_dict(load_file(str(checkpoint)), strict=True)
    model.eval().requires_grad_(False).to(device)
    head = model.proj_fc
    weights = torch.cat([head.weight, head.bias[:, None]], dim=1).cpu().double().numpy()
    return model, weights[1] - weights[0]


def encode(model, x, device, batch_size):
    """Batch only views of one recording, preserving lengths without padding."""
    import torch

    with torch.inference_mode():
        audio = torch.as_tensor(x, device=device)
        norm = torch.nn.functional.layer_norm(audio, (audio.shape[-1],))
        pred, features = zip(*(model.analysis(b) for b in norm.split(batch_size)))
        return torch.cat(pred).cpu().numpy(), torch.cat(features).cpu().numpy()


def extract(model, rows, get_source, folder, args):
    """Read a split in manifest order. Invalidate a cache hit if the views change."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        x = make_views(get_source(row), row, args.seed, args.max_seconds)
        key = sha256(x.tobytes()).hexdigest()
        path = folder / (sha256(row["ID"].encode()).hexdigest() + ".npz")
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved["key"].item() != key:
                    raise ValueError(f"Different views for {row['ID']}. Choose a fresh run directory.")
                logits, features = saved["logits"], saved["features"]
        else:
            logits, features = encode(model, x, args.device, args.batch_size)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, key=key, logits=logits, features=features)
            tmp.replace(path)
        if (logits.shape != (len(x), 2) or features.shape != (len(x), 1024)
                or not np.isfinite(logits).all() or not np.isfinite(features).all()):
            raise ValueError(f"Invalid model outputs for {row['ID']}")
        if i % 10 == 0 or i == len(rows):
            print(f"{row['Proportion']} {i}/{len(rows)}", flush=True)
        yield logits, features
