#!/usr/bin/env bash
# Linux. Needs curl and Python 3. No model or audio files belong in Git.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p telephony-assets
cd telephony-assets

python3 - <<'PY'
import hashlib
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

MODEL = ("https://huggingface.co/nii-yamagishilab/mms-300m-anti-deepfake/"
         "resolve/7928e119e09f616b2ce698892e00ca22dbaa40bf/model.safetensors")
DATA = ("https://huggingface.co/datasets/mueller91/In-The-Wild/"
        "resolve/848bdd3a2b6e254ff79ab774c867f202cc6a318f/release_in_the_wild.zip")
MODEL_HASH = "9bd5d9785bf72f91dfca8508651354946c4b307921cb358505e1b94035102224"
# Half-open ranges for the first 128 WAVs, meta.csv and ZIP central directory.
PARTS = (
    (0, 36370839, "e350c965b2a24a5678179534f75cd8088e4d880d08cbadeea89232524f1d8c31"),
    (681422363, 681556000, "8a052ea98314c0f7f29963a6e83a5359601aeb3674fd92c6ef3718f662afebd6"),
    (8157989023, 8161489023, "55fd5c6dc24497033905a322767e81d5f7c4e7ed6c38bd31fe6a51c0173fa6bd"),
)


def verify(path, start, end, expected):
    h = hashlib.sha256()
    remaining = end - start
    with path.open("rb") as f:
        f.seek(start)
        while remaining:
            chunk = f.read(min(remaining, 2**20))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    if remaining or h.hexdigest() != expected:
        raise SystemExit(f"SHA256 mismatch in {path} at offset {start}. No files replaced.")


curl = ["curl", "--fail", "-sSL", "--retry", "2", "--max-filesize"]
with TemporaryDirectory(dir=".") as tmp:
    model = Path("model.safetensors")
    staged = Path(tmp) / model.name
    if not model.exists():
        print("Downloading the NII MMS-300M checkpoint", flush=True)
        run([*curl, "1269622944", "-o", staged, MODEL], check=True)
    source = staged if staged.exists() else model
    verify(source, 0, source.stat().st_size, MODEL_HASH)
    if source == staged:
        os.link(staged, model)

    # Seek past unused members, keeping their offsets intact for zipfile.
    # This is a sparse pilot archive. Read only with --limit 128 or smaller.
    archive = Path("index-128.zip")
    staged = Path(tmp) / archive.name
    if not archive.exists():
        with staged.open("xb") as out:
            for start, end, digest in PARTS:
                print(f"Fetching In-the-Wild bytes {start} through {end-1}", flush=True)
                chunk = Path(tmp) / str(start)
                run([*curl, str(end-start), "--range", f"{start}-{end-1}",
                     "-o", chunk, DATA], check=True)
                out.seek(start)
                out.write(chunk.read_bytes())
    source = staged if staged.exists() else archive
    if source.stat().st_size != PARTS[-1][1]:
        raise SystemExit(f"Unexpected ZIP length in {source}")
    for start, end, digest in PARTS:
        verify(source, start, end, digest)
    if source == staged:
        os.link(staged, archive)
    print("Verified telephony-assets/model.safetensors and telephony-assets/index-128.zip")
PY
