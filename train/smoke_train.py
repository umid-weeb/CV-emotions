"""Repeatedly fit ONE batch to debug the setup. Not a model accuracy test."""
import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import torch
from torch import nn
from model import EmotionCNN

HERE = Path(__file__).resolve().parent
DATA = (HERE.parent / "data").resolve()
LABELS = ("Xursand", "Oddiy", "Jahldor", "Xafa")


def project_batch():
    # The manifest links variants to originals; load only the originals.
    paths = {label: {} for label in LABELS}
    with (DATA / "Augmentation_preview/manifest.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = row["label"]
            if label not in paths:
                continue
            path = (DATA / row["source_frame"]).resolve()
            if not path.is_relative_to(DATA / label) or not path.is_file():
                raise ValueError(f"Invalid curated path: {path}")
            paths[label].setdefault(row["source_id"], path)

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    examples, targets = [], []
    for class_id, label in enumerate(LABELS):
        sources = sorted(paths[label].values(), key=lambda p: ("Video_kadrlar" in p.parts, str(p)))
        if len(sources) < 2:
            raise ValueError(f"{label} needs two distinct source records for this check")
        for path in sources[:2]:
            raw = subprocess.check_output([
                ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                "-vf", "scale=32:32,format=gray", "-frames:v", "1",
                "-f", "rawvideo", "pipe:1",
            ])
            if len(raw) != 1024:
                raise ValueError(f"Could not decode 32 × 32 grayscale: {path}")
            examples.append(torch.tensor(list(raw), dtype=torch.float32).reshape(1, 32, 32) / 255)
            targets.append(class_id)
    return torch.stack(examples), torch.tensor(targets, dtype=torch.long)


def synthetic_batch():
    # A wiring check with generated shapes, not pictures or facial data.
    x = 0.05 * torch.rand(8, 1, 32, 32)
    for i in range(8):
        top = 4 + (i // 2 // 2) * 16
        left = 4 + (i // 2 % 2) * 16
        x[i, 0, top:top + 8, left:left + 8] += 0.90
    return x, torch.arange(4).repeat_interleave(2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Run without project images")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x, y = synthetic_batch() if args.synthetic else project_batch()
    assert tuple(x.shape) == (8, 1, 32, 32)
    net = EmotionCNN()
    before = next(net.parameters()).detach().clone()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003)
    objective = nn.CrossEntropyLoss()
    with torch.no_grad():
        initial = objective(net(x), y).item()

    for step in range(1, 121):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(net(x), y)
        loss.backward()
        optimizer.step()
        if step in (1, 20, 60, 120):
            print(f"Step {step}: loss {loss.item():.4f}", flush=True)

    with torch.no_grad():
        logits = net(x)
        final = objective(logits, y).item()
        correct = int((logits.argmax(dim=1) == y).sum())
    result = {
        "data": "synthetic_shapes" if args.synthetic else "project_originals",
        "batch_shape": list(x.shape),
        "updates": 120,
        "initial_loss": initial,
        "final_loss": final,
        "weights_updated": not torch.equal(before, next(net.parameters())),
        "correct_on_same_training_batch": correct,
        "validation_or_test_accuracy_measured": False,
    }
    if not (math.isfinite(final) and final < initial and result["weights_updated"]):
        raise RuntimeError("Smoke check failed")
    if not args.synthetic:
        (HERE / "smoke_result.json").write_text(json.dumps(result, indent=2) + "\n")
        torch.save({"model": net.state_dict(), "labels": LABELS, "purpose": "smoke_only"}, HERE / "smoke_only.pt")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
