"""
build_cache.py

Builds the cached-features file that run_beatrix.py reads with
--cached_features. The file holds BOTH clean and backdoored samples,
which is what lets run_beatrix.py report TPR, FPR and AUROC.

Design choices:
  * The clean samples and the backdoored samples come from DIFFERENT
    images (clean = first N rows of metadata.csv, backdoored = the
    next N rows). This stops the detector from being calibrated on the
    clean twin of an image it is later asked to judge.
  * Backdoored images whose true class is already the target class are
    skipped (stamping a trigger on a target-class image is not an attack).
  * Labels are the true dataset labels. Predictions are what the model
    actually outputs.

Run from the project root, for example:
    python3 build_cache.py \
        --checkpoint "../BackdoorBox/experiments/<run>/ckpt_epoch_200.pth" \
        --data_dir cifar10_badnets --preprocessing badnets \
        --target_label 1 --hook_layer layer4 \
        --output evidence/badnets_target1_layer4.pt
"""

import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class ImageListDataset(Dataset):

    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transform(kind, input_size):
    if kind == "badnets":
        # ToTensor only: no resize, no normalization.
        return transforms.ToTensor()
    if kind == "iad":
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.247, 0.243, 0.261)
            ),
        ])
    from data.preprocessing import get_eval_transform
    return get_eval_transform(image_size=input_size)


def run_extractor(extractor, paths, labels, transform, batch_size):

    loader = DataLoader(
        ImageListDataset(paths, labels, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    evidence = extractor.extract(loader)

    features = torch.as_tensor(evidence.features).float().cpu()
    predictions = np.asarray(evidence.predictions).astype(np.int64).reshape(-1)

    return features, predictions


def main():

    parser = argparse.ArgumentParser(
        description="Build a Beatrix cached-features file (clean + backdoored)."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", default="cifar10_badnets")
    parser.add_argument("--preprocessing", choices=["badnets", "iad", "default"], default="badnets")
    parser.add_argument("--hook_layer", default="layer4")
    parser.add_argument("--target_label", type=int, default=1,
                        help="Class the backdoor sends images to (your models use 1).")
    parser.add_argument("--num_per_set", type=int, default=4000,
                        help="Rows used for the clean set; the next rows give the backdoored set.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output", default="evidence/badnets_target1_layer4.pt")
    args = parser.parse_args()

    from evidence_extraction import EvidenceExtractor
    from utils import load_model_from_checkpoint

    device = pick_device()
    print("Device       :", device)

    model, arch_name, num_classes, input_size, _ = load_model_from_checkpoint(
        args.checkpoint, device=device
    )
    model.eval()

    print("Architecture :", arch_name)
    print("Hook layer   :", args.hook_layer)
    print("Target class :", args.target_label)

    # ---------------- READ METADATA ----------------
    meta_path = os.path.join(args.data_dir, "metadata.csv")

    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))

    n = args.num_per_set

    if 2 * n > len(rows):
        n = len(rows) // 2
        print("Not enough rows; using {} per set.".format(n))

    clean_rows = rows[:n]

    bd_rows = [
        r for r in rows[n:2 * n]
        if int(r["original_label"]) != args.target_label
    ]

    clean_paths = [
        os.path.join(args.data_dir, "clean", r["original_class"], r["clean_image"])
        for r in clean_rows
    ]
    clean_labels = np.array([int(r["original_label"]) for r in clean_rows], dtype=np.int64)

    bd_paths = [
        os.path.join(args.data_dir, "backdoored", r["backdoored_image"])
        for r in bd_rows
    ]
    bd_labels = np.array([int(r["original_label"]) for r in bd_rows], dtype=np.int64)

    print("Clean samples     :", len(clean_paths))
    print("Backdoored samples:", len(bd_paths))

    transform = build_transform(args.preprocessing, input_size)

    # ---------------- EXTRACT FEATURES ----------------
    extractor = EvidenceExtractor(
        model=model,
        hook_layer_name=args.hook_layer,
        device=device
    )

    print()
    print("Extracting clean features...")
    clean_f, clean_pred = run_extractor(
        extractor, clean_paths, clean_labels, transform, args.batch_size
    )

    print("Extracting backdoored features...")
    bd_f, bd_pred = run_extractor(
        extractor, bd_paths, bd_labels, transform, args.batch_size
    )

    extractor.remove_hook()

    # ---------------- SANITY NUMBERS ----------------
    ca = float((clean_pred == clean_labels).mean() * 100)
    asr = float((bd_pred == args.target_label).mean() * 100)

    print()
    print("=" * 50)
    print("Clean feature shape      :", tuple(clean_f.shape))
    print("Backdoor feature shape   :", tuple(bd_f.shape))
    print("Clean accuracy (CA)      : {:.2f}%".format(ca))
    print("Attack success rate (ASR): {:.2f}%".format(asr))
    print("=" * 50)

    if asr < 50:
        print("WARNING: ASR is low. Beatrix would have no backdoor to find. "
              "Check --target_label and --preprocessing before continuing.")

    # ---------------- SAVE ----------------
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cache = {
        "clean_features": clean_f,
        "backdoor_features": bd_f,
        "clean_labels": torch.as_tensor(clean_labels),
        "backdoor_labels": torch.as_tensor(bd_labels),
        "clean_predictions": torch.as_tensor(clean_pred),
        "backdoor_predictions": torch.as_tensor(bd_pred),
        "class_names": CIFAR10_NAMES,
        "meta": {
            "checkpoint": args.checkpoint,
            "hook_layer": args.hook_layer,
            "target_label": args.target_label,
            "preprocessing": args.preprocessing,
            "data_dir": args.data_dir,
            "clean_accuracy": ca,
            "attack_success_rate": asr,
        },
    }

    torch.save(cache, args.output)

    print()
    print("Saved:", args.output)
    print()
    print("Next, run Beatrix on it:")
    print(
        "  python3 run_beatrix.py --cached_features {} --class_names cifar10 "
        "--seed 0 --output results/cifar10/badnets/beatrix_badnets_cached.json".format(args.output)
    )


if __name__ == "__main__":
    main()