"""
Paper-style Beatrix, following the authors' defenses/Beatrix/Beatrix.py
(github.com/wanlunsec/Beatrix). Standalone: does not touch beatrix_detector.py.

Features must be 4D (N, C, H, W). The authors hook the INPUT of layer4
(= output of layer3) of PreActResNet18, not the output of layer4.

Intentional departures from the authors' script:
  * a class is reported only if its J* >= e^2 AND its statistic is above the
    median (their script prints |J - median| indices and applies no cut-off);
  * empty or too-small groups give a statistic of 0 instead of NaN;
  * no ground-truth target label or clean/poisoned flag is used anywhere.
"""
import numpy as np
import torch


class PaperBeatrix:
    def __init__(self, num_classes, orders=range(1, 9), k=10.0, clean_per_class=30,
                 percentile=0.95, folds=5, anomaly_threshold=np.e ** 2,
                 batch_size=64, seed=0, device="cpu"):
        self.num_classes, self.orders, self.k = num_classes, list(orders), k
        self.clean_per_class, self.percentile, self.folds = clean_per_class, percentile, folds
        self.anomaly_threshold, self.batch_size = anomaly_threshold, batch_size
        self.seed, self.device = seed, device
        self.profiles = {}

    def _gram(self, x, p):
        v = (x ** p).flatten(2)
        g = v @ v.transpose(1, 2)
        i, j = torch.triu_indices(g.shape[1], g.shape[1], device=g.device)
        g = g[:, i, j]
        g = g.sign() * g.abs() ** (1.0 / p)
        if not torch.isfinite(g).all():
            raise FloatingPointError(f"Gram overflow at order {p}; use fewer orders.")
        return g

    def _bounds(self, x):
        out = []
        for p in self.orders:
            g = self._gram(x, p)
            med = g.median(0).values
            mad = (g - med).abs().median(0).values
            out.append((med - self.k * mad, med + self.k * mad))
        return out

    def _deviation(self, x, bounds):
        scores = []
        half = x.shape[1] ** 2 / 2          # same normaliser as the authors
        for s in range(0, len(x), self.batch_size):
            b = x[s:s + self.batch_size].to(self.device).float()
            dev = 0
            for p, (lo, hi) in zip(self.orders, bounds):
                g = self._gram(b, p)
                dev = dev + (torch.relu(lo - g) / (lo + 1e-6).abs()).sum(1)
                dev = dev + (torch.relu(g - hi) / (hi + 1e-6).abs()).sum(1)
            scores.append((dev / half / len(self.orders)).cpu())
        return torch.cat(scores).numpy() if scores else np.zeros(0)

    def fit(self, clean_features, clean_classes):
        if clean_features.ndim != 4:
            raise ValueError("Need 4D (N, C, H, W) features.")
        y = np.asarray(clean_classes).reshape(-1)
        rng = np.random.default_rng(self.seed)
        self.profiles = {}
        for c in range(self.num_classes):
            idx = np.where(y == c)[0]
            if len(idx) < self.folds:
                raise ValueError(f"Class {c}: only {len(idx)} clean samples.")
            idx = rng.permutation(idx)[:self.clean_per_class]
            x = clean_features[torch.as_tensor(idx)].to(self.device).float()
            held = []
            for part in np.array_split(np.arange(len(x)), self.folds):
                train = np.setdiff1d(np.arange(len(x)), part)
                held.append(self._deviation(x[torch.as_tensor(part)],
                                            self._bounds(x[torch.as_tensor(train)])))
            d = np.sort(np.concatenate(held))
            thr = d[min(int(len(d) * self.percentile), len(d) - 1)]
            self.profiles[c] = (self._bounds(x), float(thr))
        return self

    @staticmethod
    def _kmmd(a, b):
        n, m = len(a), len(b)
        if n < 2 or m < 2:
            return 0.0
        z = torch.cat([a, b]).double()
        d = torch.cdist(z, z, compute_mode="donot_use_mm_for_euclid_dist") ** 2
        bw = (d.median() / 2).clamp(min=1e-12)
        kern = torch.exp(-d / bw) + torch.exp(-d / (2 * bw))
        mmd = kern[:n, :n].mean() + kern[n:, n:].mean() - 2 * kern[:n, n:].mean()
        return float(m * n / (m + n) * mmd)

    def detect(self, features, predictions, max_per_class=1000):
        """predictions = the backdoored model's predicted class for each sample."""
        pred = np.asarray(predictions).reshape(-1)
        if len(pred) != len(features):
            raise ValueError("features and predictions differ in length.")
        rng = np.random.default_rng(self.seed)
        scores = np.full(len(pred), np.nan)
        flags = np.zeros(len(pred), dtype=bool)
        stats = np.zeros(self.num_classes)
        for c in range(self.num_classes):
            bounds, thr = self.profiles[c]
            idx = np.where(pred == c)[0]
            if len(idx) == 0:
                continue
            x = features[torch.as_tensor(idx)]
            scores[idx] = self._deviation(x, bounds)
            flags[idx] = scores[idx] > thr
            # kernel matrix is quadratic, so subsample large classes
            keep = rng.permutation(len(idx))[:max_per_class]
            pooled = x[torch.as_tensor(keep)].float().mean(dim=(2, 3))
            f = torch.as_tensor(flags[idx][keep])
            stats[c] = self._kmmd(pooled[~f], pooled[f])
            print(f"class {c}: n={len(idx)} flagged={flags[idx].sum()} "
                  f"threshold={thr:.5g} kmmd={stats[c]:.4f}", flush=True)
        med = np.median(stats)
        mad = np.median(np.abs(stats - med))
        j_star = np.abs(stats - med) / 1.4826 / (mad + 1e-6)
        infected = [c for c in range(self.num_classes)
                    if stats[c] > med and j_star[c] >= self.anomaly_threshold]
        return {"is_backdoored": bool(infected), "infected_classes": infected,
                "anomaly_index": j_star, "kmmd": stats,
                "scores": scores, "flags": flags}