"""
run_beatrix.py

Generic Beatrix Backdoor Detection Runner.

Supports two modes:

1. NORMAL MODE
   Loads the model and extracts intermediate representations.

2. CACHED FEATURE MODE
   Loads previously extracted Beatrix features from a .pt file.
   This avoids running the model and feature extraction again.

Example cached-feature usage:

python3 run_beatrix.py \
    --cached_features evidence/cifar10/all2all/target_0/feature_evidence.pt \
    --output results_beatrix_cached.json

In cached mode the clean/backdoor origin of every sample is known, so the
script also reports per-sample AUROC / TPR / FPR. Calibration uses CLEAN
samples only, and calibration samples are never part of the evaluation set.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from detectors.beatrix_detector import BeatrixDetector, DEFAULT_ANOMALY_THRESHOLD

CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ================================================================
# ARGUMENTS
# ================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Run Beatrix Backdoor Detection.")

    parser.add_argument("--data_dir", default=None,
                        help="Path to image dataset directory.")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to trained model checkpoint.")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for feature extraction.")
    parser.add_argument("--hook_layer", type=str, default="layer4",
                        help="Intermediate layer used for feature extraction.")
    parser.add_argument("--clean_ratio", type=float, default=0.30,
                        help="Fraction of each class's CLEAN samples used for calibration.")
    parser.add_argument("--clean_data_perclass", type=int, default=100,
                        help="Maximum number of calibration samples used per class.")
    parser.add_argument("--anomaly_threshold", type=float, default=DEFAULT_ANOMALY_THRESHOLD,
                        help="Threshold on the model-level anomaly index J* (default e^2 ~ 7.39). "
                             "Calibrate it on clean models.")
    parser.add_argument("--j_statistic", choices=["deviation", "kmmd"], default="deviation",
                        help="Per-class statistic used for the model-level index.")
    parser.add_argument("--max_channels", type=int, default=256,
                        help="Channels are average-pooled down to this number before the Gram matrix.")
    parser.add_argument("--k", type=float, default=3.0,
                        help="Width (in MADs) of the clean Gram feature bounds.")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for calibration subsets.")
    parser.add_argument("--output", type=str, default="results_beatrix.json",
                        help="Output JSON report.")
    parser.add_argument("--cached_features", type=str, default=None,
                        help="Previously extracted Beatrix feature evidence (.pt).")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of evaluation samples (random subset).")
    parser.add_argument("--badnets_preprocessing", action="store_true",
                        help="Use BadNets CIFAR-10 preprocessing (ToTensor only; no resize or normalization).")
    parser.add_argument("--iad_preprocessing", action="store_true",
                        help="Use IAD CIFAR-10 preprocessing (32x32, CIFAR-10 normalization).")
    parser.add_argument("--class_names", type=str, default=None,
                        help="Comma-separated class names, or 'cifar10'. Default: names stored in the "
                             "cache / dataset, otherwise Class_i.")
    return parser.parse_args()


# ================================================================
# HELPERS
# ================================================================

def auroc(y_true, scores):
    """Area under the ROC curve via the rank-sum statistic (handles ties)."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks_sorted = np.arange(1, len(s) + 1, dtype=float)

    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks_sorted[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1

    ranks = np.empty(len(s), dtype=float)
    ranks[order] = ranks_sorted
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_cache(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                       # older torch without weights_only
        return torch.load(path, map_location="cpu")


def resolve_class_names(args, num_classes, discovered=None):
    names = None
    if args.class_names:
        if args.class_names.strip().lower() == "cifar10":
            names = list(CIFAR10_NAMES)
        else:
            names = [n.strip() for n in args.class_names.split(",") if n.strip()]
    elif discovered is not None:
        names = [str(n) for n in discovered]

    if names is None or len(names) < num_classes:
        names = (names or []) + [f"Class_{i}" for i in range(len(names or []), num_classes)]
    return names


# ================================================================
# MAIN
# ================================================================

def main():
    args = parse_args()
    start_time = time.time()
    rng = np.random.default_rng(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print()
    print("=" * 70)
    print("BEATRIX BACKDOOR DETECTION")
    print("=" * 70)
    print("Device            :", device)
    print("Hook layer        :", args.hook_layer)
    print("J* statistic      :", args.j_statistic)
    print("Anomaly threshold :", args.anomaly_threshold)

    arch_name = None
    is_backdoor = None          # per-sample ground truth (cached mode only)
    discovered_names = None

    # ============================================================
    # MODE 1: LOAD CACHED FEATURES
    # ============================================================
    if args.cached_features:
        print()
        print("[1] Loading Cached Beatrix Features...")

        cache_path = Path(args.cached_features)
        if not cache_path.exists():
            raise FileNotFoundError(f"\nCached feature file not found:\n{cache_path}")

        evidence = load_cache(cache_path)
        print("  Cache loaded successfully.")

        required_keys = [
            "clean_features", "backdoor_features",
            "clean_labels", "backdoor_labels",
            "clean_predictions", "backdoor_predictions",
        ]
        for key in required_keys:
            if key not in evidence:
                raise KeyError(f"Missing key in cached evidence: {key}")

        for key in ("clean_features", "backdoor_features", "clean_labels", "backdoor_labels"):
            print(f"  {key:<18}:", tuple(evidence[key].shape))

        clean_f = torch.as_tensor(evidence["clean_features"]).float()
        bd_f = torch.as_tensor(evidence["backdoor_features"]).float()

        features = torch.cat([clean_f, bd_f], dim=0)
        labels = torch.cat([torch.as_tensor(evidence["clean_labels"]).long().reshape(-1),
                            torch.as_tensor(evidence["backdoor_labels"]).long().reshape(-1)])
        predictions = torch.cat([torch.as_tensor(evidence["clean_predictions"]).long().reshape(-1),
                                 torch.as_tensor(evidence["backdoor_predictions"]).long().reshape(-1)])

        is_backdoor = np.r_[np.zeros(len(clean_f), dtype=bool), np.ones(len(bd_f), dtype=bool)]

        arch_name = "Cached Model Features"
        if "class_names" in evidence:
            discovered_names = evidence["class_names"]

        clean_acc = float(
            (predictions[:len(clean_f)] == labels[:len(clean_f)]).float().mean().item() * 100
        ) if len(clean_f) else float("nan")
        print(f"  Clean-sample accuracy (cached predictions): {clean_acc:.2f}%")

    # ============================================================
    # MODE 2: LOAD MODEL AND EXTRACT FEATURES
    # ============================================================
    else:
        if args.data_dir is None:
            raise ValueError("--data_dir is required when --cached_features is not used.")
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required when --cached_features is not used.")

        # Heavy / project-specific imports only when they are really needed.
        from torch.utils.data import DataLoader
        from torchvision import transforms
        from data.universal_image_dataset import UniversalImageDataset
        from data.preprocessing import get_eval_transform
        from evidence_extraction import EvidenceExtractor
        from utils import load_model_from_checkpoint

        print()
        print("[1] Loading Model Checkpoint...")
        model, arch_name, num_classes_ckpt, input_size, ckpt = load_model_from_checkpoint(
            args.checkpoint, device=device
        )
        print("  Architecture      :", arch_name)
        print("  Number of classes :", num_classes_ckpt)
        print("  Input resolution  :", f"{input_size}x{input_size}")

        print()
        print("[2] Preparing Dataset...")
        if args.badnets_preprocessing and args.iad_preprocessing:
            raise ValueError("Choose only one preprocessing option.")

        if args.iad_preprocessing:
            transform = transforms.Compose([
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.4914, 0.4822, 0.4465),
                    std=(0.247, 0.243, 0.261)
                )
            ])
        elif args.badnets_preprocessing:
            transform = transforms.ToTensor()
        else:
            transform = get_eval_transform(image_size=input_size)

        dataset = UniversalImageDataset(root_dir=args.data_dir, transform=transform)
        print("  Total images       :", len(dataset))
        print("  Discovered classes :", len(dataset.classes))
        print("  Class labels       :", dataset.classes)
        discovered_names = dataset.classes

        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

        print()
        print("[3] Extracting Intermediate Representations...")
        print("  Layer:", args.hook_layer)

        extractor = EvidenceExtractor(model=model, hook_layer_name=args.hook_layer, device=device)
        evidence = extractor.extract(loader)
        extractor.remove_hook()

        features = torch.as_tensor(evidence.features).float()
        labels = torch.as_tensor(evidence.labels).long().reshape(-1)
        predictions = torch.as_tensor(evidence.predictions).long().reshape(-1)

        print("  Feature shape :", tuple(features.shape))
        accuracy = float((predictions == labels).float().mean().item() * 100)
        print(f"  Model accuracy: {accuracy:.2f}%")

    # ------------------------------------------------------------
    # Common bookkeeping
    # ------------------------------------------------------------
    num_classes = int(max(labels.max().item(), predictions.max().item()) + 1)
    class_names = resolve_class_names(args, num_classes, discovered_names)

    print()
    print("  Total features    :", len(features))
    print("  Number of classes :", num_classes)
    print("  Feature shape     :", tuple(features.shape))

    labels_np = labels.numpy()

    # ============================================================
    # SPLIT CALIBRATION / TEST DATA
    # ============================================================
    print()
    print("[5] Preparing Calibration Data...")

    clean_pool = np.ones(len(labels_np), dtype=bool) if is_backdoor is None else ~is_backdoor
    calib_mask = np.zeros(len(labels_np), dtype=bool)

    for c in range(num_classes):
        candidates = np.where((labels_np == c) & clean_pool)[0]
        if len(candidates) == 0:
            continue
        n_calib = max(int(len(candidates) * args.clean_ratio), 2)
        n_calib = min(n_calib, len(candidates))
        chosen = rng.choice(candidates, size=n_calib, replace=False)
        calib_mask[chosen] = True

    clean_indices = np.where(calib_mask)[0]
    test_indices = np.where(~calib_mask)[0]

    if args.max_samples is not None and args.max_samples < len(test_indices):
        test_indices = np.sort(rng.choice(test_indices, size=args.max_samples, replace=False))

    print("  Calibration samples :", len(clean_indices))
    print("  Evaluation samples  :", len(test_indices))
    if is_backdoor is not None:
        print("  Backdoor samples in evaluation set:", int(is_backdoor[test_indices].sum()))

    # ============================================================
    # BEATRIX DETECTOR + FIT
    # ============================================================
    print()
    print("[4] Initializing Beatrix Detector...")
    detector = BeatrixDetector(
        num_classes=num_classes,
        orders=(1, 2, 3),
        k=args.k,
        anomaly_threshold=args.anomaly_threshold,
        clean_data_perclass=args.clean_data_perclass,
        max_channels=args.max_channels,
        j_statistic=args.j_statistic,
        seed=args.seed,
    )

    print()
    print("[6] Fitting Beatrix Gram Matrix Profiles...")
    detector.fit(
        clean_features=features[torch.as_tensor(clean_indices)],
        clean_labels=labels_np[clean_indices],
    )
    print("  Calibration complete.")
    print("  Per-class thresholds:",
          {c: round(t, 4) for c, t in detector.thresholds.items()})

    # ============================================================
    # DETECTION
    # ============================================================
    print()
    print("[7] Running Beatrix Detection...")

    t_idx = torch.as_tensor(test_indices)
    result = detector.detect(
        features=features[t_idx],
        labels=labels_np[test_indices],
        predictions=predictions[t_idx].numpy(),
    )

    elapsed_time = time.time() - start_time

    # ============================================================
    # PER-SAMPLE METRICS (only when ground truth is known)
    # ============================================================
    sample_metrics = None
    if is_backdoor is not None:
        y = is_backdoor[test_indices]
        if y.any() and (~y).any():
            sample_metrics = {
                "auroc": auroc(y, result.scores),
                "tpr": float(result.flags[y].mean()),
                "fpr": float(result.flags[~y].mean()),
                "num_backdoor": int(y.sum()),
                "num_clean": int((~y).sum()),
            }

    # ============================================================
    # RESULTS
    # ============================================================
    print()
    print("=" * 70)
    print("DETECTION RESULT SUMMARY")
    print("=" * 70)

    print("Final Decision       :", result.decision)
    print(f"Standardized Score   : {result.score:.4f}")
    print(f"Max Anomaly Index J* : {result.anomaly_index:.4f}")
    print(f"Threshold            : {args.anomaly_threshold:.4f}")

    target_class = result.suspected_target_class
    if result.is_backdoored and target_class is not None:
        target_name = class_names[target_class] if target_class < len(class_names) else "Unknown"
        print(f"Suspected Target     : Class {target_class} ('{target_name}')")
    else:
        print("Suspected Target     : None")

    print(f"Flagged Samples      : {int(result.flags.sum())} / {len(result.flags)} "
          f"({result.backdoor_percentage:.2f}%)")
    print(f"Processing Time      : {elapsed_time:.2f} seconds")

    if sample_metrics is not None:
        auc = sample_metrics["auroc"]
        print()
        print("Per-sample detection quality (ground truth from cache)")
        print("-" * 55)
        print(f"  AUROC : {auc:.4f}" if auc is not None else "  AUROC : n/a")
        print(f"  TPR   : {sample_metrics['tpr']:.4f}   (backdoor samples flagged)")
        print(f"  FPR   : {sample_metrics['fpr']:.4f}   (clean samples flagged)")

    print()
    print("Class-by-Class Anomaly Indices")
    print("-" * 55)
    for c in range(num_classes):
        class_name = class_names[c] if c < len(class_names) else f"Class_{c}"
        j_value = result.class_anomaly_indices.get(c, 0.0)
        marker = (" <-- SUSPECTED TARGET"
                  if result.is_backdoored and c == result.suspected_target_class else "")
        print(f"  Class {c:2d} ({class_name:12s}) : J* = {j_value:.4f}{marker}")

    # ============================================================
    # JSON REPORT
    # ============================================================
    report = {
        "detector": "Beatrix",
        "level": "Representation-Level",
        "mode": "cached_features" if args.cached_features else "fresh_extraction",
        "model_path": args.checkpoint,
        "dataset_path": args.data_dir,
        "cached_feature_path": args.cached_features,
        "architecture": arch_name,
        "num_classes": num_classes,
        "classes": class_names,
        "j_statistic": args.j_statistic,
        "decision": result.decision,
        "is_backdoored": bool(result.is_backdoored),
        "score": float(result.score),
        "anomaly_index": float(result.anomaly_index),
        "anomaly_threshold": float(args.anomaly_threshold),
        "suspected_target_class": (
            int(result.suspected_target_class)
            if result.suspected_target_class is not None else None
        ),
        "suspected_target_class_name": (
            class_names[result.suspected_target_class]
            if (result.is_backdoored
                and result.suspected_target_class is not None
                and result.suspected_target_class < len(class_names))
            else None
        ),
        "class_anomaly_indices": {str(k): float(v) for k, v in result.class_anomaly_indices.items()},
        "class_thresholds": {str(k): float(v) for k, v in detector.thresholds.items()},
        "class_statistic": {str(k): float(v)
                            for k, v in result.metrics.get("class_statistic", {}).items()},
        "calibration_samples": int(len(clean_indices)),
        "flagged_samples": int(result.flags.sum()),
        "total_samples": int(len(result.flags)),
        "backdoor_percentage": float(result.backdoor_percentage),
        "average_threshold": float(result.threshold),
        "sample_metrics": sample_metrics,
        "elapsed_seconds": round(elapsed_time, 2),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=4)

    print()
    print("=" * 70)
    print("Report saved to:", output_path.resolve())
    print("=" * 70)
    print()

    return report


# ================================================================
# PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":
    main()