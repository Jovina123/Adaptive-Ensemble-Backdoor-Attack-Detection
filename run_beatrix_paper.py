"""Usage: python3 run_beatrix_paper.py evidence/<cache>.pt [more caches...]"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from beatrix_paper import PaperBeatrix

import os; PER_CLASS, SEED, NUM_CLASSES = 30, int(os.environ.get("SEED", 0)), 10

for path in sys.argv[1:]:
    print(f"\n===== {path} =====", flush=True)
    c = torch.load(path, map_location="cpu", weights_only=False)
    clean = c["clean_features"].float()
    bd = c["backdoor_features"].float()
    cp = c["clean_predictions"].numpy().reshape(-1)
    bp = c["backdoor_predictions"].numpy().reshape(-1)

    # 30 clean samples per predicted class form the reference and are not tested
    rng = np.random.default_rng(SEED)
    ref = np.concatenate([rng.permutation(np.where(cp == k)[0])[:PER_CLASS]
                          for k in range(NUM_CLASSES)])
    rest = np.setdiff1d(np.arange(len(cp)), ref)

    det = PaperBeatrix(NUM_CLASSES, clean_per_class=PER_CLASS, seed=SEED)
    det.fit(clean[torch.as_tensor(ref)], cp[ref])
    test = torch.cat([clean[torch.as_tensor(rest)], bd])
    r = det.detect(test, np.concatenate([cp[rest], bp]))

    # ground truth is used only here, for reporting
    fpr = float(r["flags"][:len(rest)].mean())
    trig = float(r["flags"][len(rest):].mean())
    out = {
        "cache": path,
        "feature_shape": list(clean.shape[1:]),
        "is_backdoored": r["is_backdoored"],
        "infected_classes": r["infected_classes"],
        "max_anomaly_index": float(r["anomaly_index"].max()),
        "anomaly_index": r["anomaly_index"].tolist(),
        "clean_flag_rate": fpr,
        "triggered_flag_rate": trig,
    }
    print(f"Backdoored: {out['is_backdoored']}  classes: {out['infected_classes']}  "
          f"max index: {out['max_anomaly_index']:.2f}")
    print(f"Clean flagged: {fpr:.2%}   Triggered flagged: {trig:.2%}")
    name = f"results_beatrix_paper_{Path(path).stem}_ref{SEED}.json"
    Path(name).write_text(json.dumps(out, indent=2))
    print("Saved", name)