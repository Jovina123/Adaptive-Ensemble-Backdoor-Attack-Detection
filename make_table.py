import csv
import glob
import json
import os

import numpy as np
import torch


RESULTS_DIR = "results/cifar10"
OUT_CSV = os.path.join(RESULTS_DIR, "metrics_table.csv")
THRESHOLD = 7.389


def R(*parts):
    return os.path.join(RESULTS_DIR, *parts)


# (row name, true target class, 'deviation' runs, 'kmmd' runs, cache with CA / ASR)
ATTACKS = [
    (
        "Patch (BadNets)", 1,
        R("badnets", "beatrix_badnets_seed*.json"),
        R("badnets", "beatrix_badnets_kmmd_seed*.json"),
        "evidence/badnets_target1_layer4.pt",
    ),
    (
        "Blend", 1,
        R("blended", "beatrix_blended_seed*.json"),
        R("blended", "beatrix_blended_kmmd_seed*.json"),
        "evidence/blended_target1_layer4.pt",
    ),
    (
        "Dynamic, project ckpt, epoch 26", 0,
        R("dynamic", "beatrix_dynamic_seed*.json"),
        R("dynamic", "beatrix_dynamic_kmmd_seed*.json"),
        "evidence/dynamic_all2one_target0_layer4.pt",
    ),
    (
        "Dynamic, project ckpt, epoch 28", 0,
        R("dynamic", "beatrix_dynamic_ep28_deviation_seed*.json"),
        R("dynamic", "beatrix_dynamic_ep28_kmmd_seed*.json"),
        "evidence/dynamic_ep28_layer4.pt",
    ),
    (
        "Dynamic, project ckpt, epoch 31", 0,
        R("dynamic", "beatrix_dynamic_ep31_deviation_seed*.json"),
        R("dynamic", "beatrix_dynamic_ep31_kmmd_seed*.json"),
        "evidence/dynamic_ep31_layer4.pt",
    ),
]

# (label, file prefix). Files are <prefix>_<statistic>_seed<N>.json
CONTROLS = [
    ("Clean model 1, patch images", "ctl_clean1_patch"),
    ("Clean model 1, blend images", "ctl_clean1_blend"),
    ("Clean model 2, patch images", "ctl_clean2_patch"),
    ("Clean model 2, blend images", "ctl_clean2_blend"),
    ("Clean classifier, dynamic images (epoch 26)", "ctl_clean_dynamic"),
    ("Clean classifier, dynamic images (epoch 28)", "ctl_dynamic_ep28"),
    ("Clean classifier, dynamic images (epoch 31)", "ctl_dynamic_ep31"),
]

# No working backdoor in these trained models (recorded poisoned accuracy).
NOT_EVALUATED = [
    ("Dynamic (BackdoorBox IAD run)", "11.09% (checkpoint record)"),
    ("Invisible (ISSBA)", "12.56% / 12.71% (training logs, two runs)"),
]


def load_runs(pattern):

    runs = []

    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            runs.append(json.load(f))

    return runs


def derive(report):
    """Per-seed sample-level numbers from one Beatrix report."""

    s = report.get("sample_metrics")

    if not s:
        return {}

    n_bd = s["num_backdoor"]
    n_cl = s["num_clean"]

    tp = round(s["tpr"] * n_bd)
    fp = round(s["fpr"] * n_cl)
    tn = n_cl - fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = s["tpr"]

    if precision == precision and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = np.nan

    return {
        "TPR": recall,
        "FPR": s["fpr"],
        "Precision": precision,
        "F1": f1,
        "Accuracy": (tp + tn) / (n_bd + n_cl),
        "AUROC": s["auroc"],
    }


def mean_std(values, scale=1.0, digits=1):

    vals = np.array([v for v in values if v is not None], dtype=float)
    vals = vals[~np.isnan(vals)]

    if len(vals) == 0:
        return "n/a"

    m = vals.mean() * scale

    if len(vals) == 1:
        return "{:.{d}f}".format(m, d=digits)

    s = vals.std(ddof=1) * scale

    return "{:.{d}f} +/- {:.{d}f}".format(m, s, d=digits)


def read_meta(cache_path):
    """CA and ASR are stored inside the feature cache by the cache builders."""

    if not os.path.exists(cache_path):
        return None, None

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    meta = cache.get("meta", {})

    return meta.get("clean_accuracy"), meta.get("attack_success_rate")


def decision_cell(runs, target):
    """('x of n (k right class)', 'mean +/- std of max J*')"""

    if not runs:
        return "n/a", "n/a"

    flagged = [r for r in runs if r.get("decision") == "BACKDOOR"]

    text = "{} of {}".format(len(flagged), len(runs))

    if target is not None and flagged:

        right = sum(1 for r in flagged if r.get("suspected_target_class") == target)
        text += " ({} right class)".format(right)

    return text, mean_std([r["anomaly_index"] for r in runs], 1, 2)


def control_cell(runs):
    """('x of n flagged', 'highest max J*')"""

    if not runs:
        return "n/a", "n/a"

    flagged = sum(1 for r in runs if r.get("decision") == "BACKDOOR")
    highest = max(r["anomaly_index"] for r in runs)

    return "{} of {}".format(flagged, len(runs)), "{:.2f}".format(highest)


def print_table(title, header, rows):

    print()
    print(title)
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")

    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():

    # ---------------- TABLE 1: SAMPLE-LEVEL ----------------
    h1 = ["Attack", "Seeds", "CA %", "ASR %", "TPR %", "FPR %",
          "Precision %", "F1", "Accuracy %", "AUROC"]
    t1 = []

    for name, target, dev_pat, kmmd_pat, cache_path in ATTACKS:

        runs = load_runs(dev_pat)

        if not runs:
            t1.append([name, "no result files"] + [""] * (len(h1) - 2))
            continue

        per_seed = [derive(r) for r in runs]

        ca, asr = read_meta(cache_path)

        t1.append([
            name,
            str(len(runs)),
            "{:.2f}".format(ca) if ca is not None else "n/a",
            "{:.2f}".format(asr) if asr is not None else "n/a",
            mean_std([d.get("TPR") for d in per_seed], 100),
            mean_std([d.get("FPR") for d in per_seed], 100),
            mean_std([d.get("Precision") for d in per_seed], 100),
            mean_std([d.get("F1") for d in per_seed], 1, 3),
            mean_std([d.get("Accuracy") for d in per_seed], 100),
            mean_std([d.get("AUROC") for d in per_seed], 1, 3),
        ])

    for name, note in NOT_EVALUATED:
        t1.append([name, "-", "-", "ASR " + note, "not evaluated"] + [""] * (len(h1) - 5))

    print_table("TABLE 1: sample-level detection (same for both statistics)", h1, t1)

    # ---------------- TABLE 2: MODEL-LEVEL DECISION ----------------
    h2 = ["Attack", "deviation: flagged", "deviation: max J*",
          "kmmd: flagged", "kmmd: max J*"]
    t2 = []

    for name, target, dev_pat, kmmd_pat, cache_path in ATTACKS:

        d_text, d_j = decision_cell(load_runs(dev_pat), target)
        k_text, k_j = decision_cell(load_runs(kmmd_pat), target)

        t2.append([name, d_text, d_j, k_text, k_j])

    print_table(
        "TABLE 2: model-level decision (threshold {}; 'right class' = named the true target)".format(THRESHOLD),
        h2, t2
    )

    # ---------------- TABLE 3: CONTROLS ----------------
    h3 = ["Control (no backdoor)", "deviation: flagged", "deviation: highest J*",
          "kmmd: flagged", "kmmd: highest J*"]
    t3 = []

    for label, prefix in CONTROLS:

        d_text, d_j = control_cell(load_runs(R("clean", prefix + "_deviation_seed*.json")))
        k_text, k_j = control_cell(load_runs(R("clean", prefix + "_kmmd_seed*.json")))

        t3.append([label, d_text, d_j, k_text, k_j])

    print_table("TABLE 3: clean-model controls (expected: 0 flagged)", h3, t3)

    # ---------------- WRITE CSV ----------------
    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(OUT_CSV, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["TABLE 1: sample-level detection"])
        writer.writerow(h1)
        writer.writerows(t1)
        writer.writerow([])

        writer.writerow(["TABLE 2: model-level decision"])
        writer.writerow(h2)
        writer.writerows(t2)
        writer.writerow([])

        writer.writerow(["TABLE 3: clean-model controls"])
        writer.writerow(h3)
        writer.writerows(t3)

    print()
    print("Saved:", OUT_CSV)
    print()
    print(
        "Notes: each row comes from ONE trained model; the +/- shows variation "
        "from calibration samples across seeds only, not from training. "
        "All runs use Gram orders 1-3 and the default threshold {}. "
        "Precision, F1 and Accuracy are derived from the saved TPR, FPR and "
        "sample counts.".format(THRESHOLD)
    )


if __name__ == "__main__":
    main()