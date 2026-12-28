"""
detectors/beatrix_detector.py

Core Beatrix representation-level backdoor detector based on:
    W. Ma, D. Wang, R. Sun, M. Xue, S. Wen, and Y. Xiang,
    "The 'Beatrix' Resurrections: Robust Backdoor Detection via Gram Matrices,"
    Network and Distributed System Security Symposium (NDSS), 2023.

Key Capabilities:
    1. Higher-order Gram matrix formulation: G_p = (v^p (v^p)^T)^(1/p)
    2. Upper-triangular feature extraction with spatial and channel stabilization
    3. Class-conditional clean reference profiles (Median + MAD)
    4. Two-sided deviation scoring for individual sample anomaly detection
    5. Model-level Anomaly Index (J*) via Median Absolute Deviation (MAD) across classes
    6. Identification of the suspected infected target class
    7. Standardized confidence score in [0, 1] for Adaptive Ensemble Fusion (Module 5)
    8. Full compliance with the BaseDetector interface for ensemble integration

Changes relative to the previous version (all intended to remove false alarms
on clean models and to make the code robust):
    * Per-class thresholds are estimated with cross-fitting (k-fold) instead of
      a ~6-sample validation split, and are floored so they cannot collapse to 0.
    * Deviation is normalised by the clean MAD (not by |bound|, which blows up
      near zero) and the default bound width is k=3 (k=10 made most scores 0).
    * The model-level statistic J_c is now the SAME quantity for every class
      (previously three incomparable quantities were mixed in one MAD).
    * J* is ONE-SIDED (a low outlier class is not evidence of a backdoor) and
      has a relative floor on the MAD scale.
    * Default decision threshold is e^2 (~7.39) instead of 2.0, because a
      MAD index over ~10 classes exceeds 2.0 by chance in roughly half of
      clean models. Calibrate it on clean models for your setting.
    * KMMD kernels use torch.cdist (no (n1, n2, dim) tensor), so wide features
      no longer exhaust memory.
    * Calibration subsets are random (seeded), not "the first N samples".
    * Clear errors for shape mismatches, missing classes and degenerate inputs.
"""

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from detectors.base import BaseDetector

# Default model-level decision threshold on J*: e^2 ~= 7.39.
DEFAULT_ANOMALY_THRESHOLD = float(np.e ** 2)


@dataclass
class BeatrixResult:
    """Complete results from the Beatrix detection run."""
    is_backdoored: bool
    decision: str
    score: float
    suspected_target_class: Optional[int]
    anomaly_index: float
    class_anomaly_indices: Dict[int, float]
    scores: np.ndarray
    flags: np.ndarray
    backdoor_percentage: float
    threshold: float
    predictions: np.ndarray
    true_labels: np.ndarray
    metrics: dict = field(default_factory=dict)


# ----------------------------------------------------------------------
# Kernel / MMD utilities
# ----------------------------------------------------------------------

def compute_gaussian_kernel(
    x1: torch.Tensor,
    x2: torch.Tensor,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
) -> torch.Tensor:
    """
    Multi-scale Gaussian RBF kernel matrix between x1 (n1, d) and x2 (n2, d).
    Uses torch.cdist, so memory is O(n1 * n2) rather than O(n1 * n2 * d).
    """
    x1 = x1.detach().float()
    x2 = x2.detach().float()

    dist_sq = torch.cdist(
        x1, x2, p=2.0, compute_mode="donot_use_mm_for_euclid_dist"
    ).pow(2)

    # Median heuristic for the base bandwidth.
    bandwidth = float(torch.median(dist_sq.reshape(-1)).item())
    if not np.isfinite(bandwidth) or bandwidth < 1e-8:
        bandwidth = 1.0

    bandwidth = bandwidth / (kernel_mul ** (kernel_num // 2))
    bandwidths = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]

    kernel_val = torch.zeros_like(dist_sq)
    for b in bandwidths:
        kernel_val = kernel_val + torch.exp(-dist_sq / (b + 1e-8))
    return kernel_val


def compute_kmmd_distance(x1: torch.Tensor, x2: torch.Tensor) -> float:
    """
    Kernel Maximum Mean Discrepancy (biased estimator) scaled by
    (m * n) / (m + n). NOTE: the scaling makes the value depend on the sample
    sizes; use mmd2_unbiased() when values of different classes are compared.
    """
    if x1.shape[0] == 0 or x2.shape[0] == 0:
        return 0.0

    n = x1.shape[0]
    m = x2.shape[0]

    x_total = torch.cat([x1.float(), x2.float()], dim=0)
    k_matrix = compute_gaussian_kernel(x_total, x_total, kernel_mul=2.0, kernel_num=3)

    x1x1 = k_matrix[:n, :n]
    x2x2 = k_matrix[n:, n:]
    x1x2 = k_matrix[:n, n:]

    diff = torch.mean(x1x1) + torch.mean(x2x2) - 2.0 * torch.mean(x1x2)
    scaling = (m * n) / (m + n)
    kmmd = scaling * torch.clamp(diff, min=0.0)
    return float(kmmd.item())


def mmd2_unbiased(x: torch.Tensor, y: torch.Tensor) -> float:
    """Unbiased MMD^2 estimate (no sample-size scaling; may be slightly < 0)."""
    n, m = x.shape[0], y.shape[0]
    if n < 2 or m < 2:
        return 0.0

    xy = torch.cat([x.float(), y.float()], dim=0)
    k = compute_gaussian_kernel(xy, xy, kernel_mul=2.0, kernel_num=3)

    kxx = k[:n, :n]
    kyy = k[n:, n:]
    kxy = k[:n, n:]

    sxx = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
    syy = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
    return float((sxx + syy - 2.0 * kxy.mean()).item())


# ----------------------------------------------------------------------
# Gram feature profile
# ----------------------------------------------------------------------

class GramFeatureProfile:
    """
    Learns class-conditional representation statistics from clean samples
    using higher-order Gram matrices.
    """

    def __init__(
        self,
        orders: Tuple[int, ...] = (1, 2, 3),
        k: float = 3.0,
        max_channels: int = 256,
        mad_floor: float = 1e-3,
        batch_size: int = 64,
    ):
        self.orders = list(orders)
        self.k = float(k)
        self.max_channels = int(max_channels)
        self.mad_floor = float(mad_floor)
        self.batch_size = int(batch_size)

        self.medians: Dict[int, torch.Tensor] = {}
        self.mads: Dict[int, torch.Tensor] = {}
        self.lower_bounds: Dict[int, torch.Tensor] = {}
        self.upper_bounds: Dict[int, torch.Tensor] = {}
        self.threshold: Optional[float] = None

        self._triu_cache: Dict[Tuple[int, str], torch.Tensor] = {}

    # ------------------------------------------------------------------

    def _triu(self, c: int, device: torch.device) -> torch.Tensor:
        key = (c, str(device))
        if key not in self._triu_cache:
            self._triu_cache[key] = torch.triu_indices(c, c, device=device)
        return self._triu_cache[key]

    def _prepare_features(self, features: torch.Tensor) -> torch.Tensor:
        """Ensures features are 4D (N, C, H, W) and bounds the channel dimension."""
        if not torch.is_tensor(features):
            features = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        features = features.float()

        if features.dim() == 2:
            features = features.unsqueeze(-1).unsqueeze(-1)      # (N, C, 1, 1)
        elif features.dim() == 3:
            features = features.unsqueeze(-1)                    # (N, C, L, 1)
        elif features.dim() != 4:
            raise ValueError(
                f"Features must have 2, 3 or 4 dimensions, got shape {tuple(features.shape)}."
            )

        c = features.shape[1]
        if c > self.max_channels:
            # Average-pool neighbouring channels to bound the Gram size.
            features = F.adaptive_avg_pool3d(
                features.unsqueeze(1),
                (self.max_channels, features.shape[2], features.shape[3]),
            ).squeeze(1)

        return features

    def _batch_grams(self, batch: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Upper-triangular stabilised Gram vectors for every order (one batch)."""
        batch = self._prepare_features(batch)
        n, c, h, w = batch.shape
        s = max(h * w, 1)

        x = batch.reshape(n, c, s)

        if s > 1:
            # Per-channel spatial L2 normalisation (prevents power overflow).
            norm = torch.norm(x, p=2, dim=2, keepdim=True).clamp(min=1e-6)
        else:
            # A single spatial position: per-channel normalisation would turn
            # every value into +-1, so scale each sample by its max |value|.
            norm = x.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        x = x / norm

        idx = self._triu(c, x.device)
        out: Dict[int, torch.Tensor] = {}

        for order in self.orders:
            powered = torch.sign(x) * torch.abs(x).pow(order)
            gram = torch.bmm(powered, powered.transpose(1, 2)) / s
            gram = torch.nan_to_num(gram, nan=0.0, posinf=1.0, neginf=-1.0)
            gram = torch.sign(gram) * torch.abs(gram).clamp(min=1e-12).pow(1.0 / order)
            out[order] = gram[:, idx[0], idx[1]]

        return out

    # ------------------------------------------------------------------

    @torch.no_grad()
    def compute_grams(self, features: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Gram vectors for all samples and all orders: {order: (N, D)}."""
        if not torch.is_tensor(features):
            features = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        n = features.shape[0]
        if n == 0:
            raise ValueError("Cannot compute Gram features for an empty batch.")

        pieces: Dict[int, List[torch.Tensor]] = {o: [] for o in self.orders}
        for start in range(0, n, self.batch_size):
            batch_grams = self._batch_grams(features[start:start + self.batch_size])
            for o in self.orders:
                pieces[o].append(batch_grams[o])
        return {o: torch.cat(pieces[o], dim=0) for o in self.orders}

    def gram_features(self, features: torch.Tensor, order: int) -> torch.Tensor:
        """
        Stabilised higher-order Gram features for one order:
            G_p = ( (v^p (v^p)^T) / S )^(1/p)   (upper triangle, incl. diagonal)
        """
        saved = self.orders
        try:
            self.orders = [order]
            return self.compute_grams(features)[order]
        finally:
            self.orders = saved

    # ------------------------------------------------------------------

    def calibrate_from_grams(self, grams: Dict[int, torch.Tensor]):
        """Builds the clean reference profile (median and MAD) from Gram vectors."""
        n = next(iter(grams.values())).shape[0]
        if n < 2:
            raise ValueError("At least 2 clean samples are required for calibration.")

        self.medians, self.mads = {}, {}
        self.lower_bounds, self.upper_bounds = {}, {}

        for order in self.orders:
            gram = grams[order]
            median = torch.median(gram, dim=0).values
            mad = torch.median(torch.abs(gram - median), dim=0).values
            mad = torch.clamp(mad, min=self.mad_floor)

            self.medians[order] = median
            self.mads[order] = mad
            self.lower_bounds[order] = median - self.k * mad
            self.upper_bounds[order] = median + self.k * mad

    def calibrate(self, clean_features: torch.Tensor):
        """Builds clean reference profile (median and MAD) for each order."""
        if not torch.is_tensor(clean_features):
            clean_features = torch.as_tensor(np.asarray(clean_features), dtype=torch.float32)
        if clean_features.shape[0] < 2:
            raise ValueError("At least 2 clean samples are required for calibration.")
        self.calibrate_from_grams(self.compute_grams(clean_features))

    def deviation_from_grams(self, grams: Dict[int, torch.Tensor]) -> np.ndarray:
        """
        Two-sided deviation: 0 for Gram features inside [lower, upper], otherwise
        the distance to the violated bound in units of the clean MAD.
        Averaged over features, then over orders.
        """
        if not self.lower_bounds:
            raise RuntimeError("Profile must be calibrated before deviation().")

        per_order = []
        for order in self.orders:
            g = grams[order]
            lower = self.lower_bounds[order].to(g.device)
            upper = self.upper_bounds[order].to(g.device)
            mad = self.mads[order].to(g.device)

            excess = torch.relu(lower - g) + torch.relu(g - upper)
            per_order.append((excess / mad).mean(dim=1))

        scores = torch.stack(per_order, dim=1).mean(dim=1)
        return scores.detach().cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def deviation(self, features: torch.Tensor) -> np.ndarray:
        """Per-sample deviation from the calibrated clean profile (batched)."""
        if not self.lower_bounds:
            raise RuntimeError("Profile must be calibrated before deviation().")
        if not torch.is_tensor(features):
            features = torch.as_tensor(np.asarray(features), dtype=torch.float32)

        n = features.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        out = []
        for start in range(0, n, self.batch_size):
            grams = self._batch_grams(features[start:start + self.batch_size])
            out.append(self.deviation_from_grams(grams))
        return np.concatenate(out)


# ----------------------------------------------------------------------
# Detector
# ----------------------------------------------------------------------

def _as_numpy(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class BeatrixDetector(BaseDetector):
    """
    Representation-level Backdoor Detector using Higher-Order Gram Matrices.
    Satisfies BaseDetector interface for ensemble compatibility.
    """

    name = "beatrix"

    def __init__(
        self,
        num_classes: int,
        orders: Tuple[int, ...] = (1, 2, 3),
        threshold_percentile: float = 95.0,
        k: float = 3.0,
        anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
        clean_data_perclass: int = 100,
        max_channels: int = 256,
        cv_folds: int = 5,
        j_statistic: str = "deviation",
        min_class_samples: int = 10,
        max_kmmd_samples: int = 100,
        ratio_cap: float = 10.0,
        min_threshold: float = 1e-6,
        seed: int = 0,
    ):
        if j_statistic not in ("deviation", "kmmd"):
            raise ValueError("j_statistic must be 'deviation' or 'kmmd'.")

        self.num_classes = int(num_classes)
        self.orders = list(orders)
        self.threshold_percentile = float(threshold_percentile)
        self.k = float(k)
        self.anomaly_threshold = float(anomaly_threshold)
        self.clean_data_perclass = clean_data_perclass
        self.max_channels = int(max_channels)
        self.cv_folds = int(cv_folds)
        self.j_statistic = j_statistic
        self.min_class_samples = int(min_class_samples)
        self.max_kmmd_samples = int(max_kmmd_samples)
        self.ratio_cap = float(ratio_cap)
        self.min_threshold = float(min_threshold)
        self.seed = int(seed)

        self.profiles: Dict[int, GramFeatureProfile] = {}
        self.thresholds: Dict[int, float] = {}
        self.val_scores: Dict[int, np.ndarray] = {}
        self.global_threshold: Optional[float] = None
        # Spatially pooled clean features per class, shape (n, C). Used by the
        # optional 'kmmd' statistic.
        self.clean_features_per_class: Dict[int, torch.Tensor] = {}
        self._feature_tail: Optional[Tuple[int, ...]] = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pool(features: torch.Tensor) -> torch.Tensor:
        """(N, C, ...) -> (N, C) by averaging all trailing dimensions."""
        f = features.float()
        if f.dim() > 2:
            f = f.reshape(f.shape[0], f.shape[1], -1).mean(dim=2)
        return f

    def _to_features(self, features) -> torch.Tensor:
        if not torch.is_tensor(features):
            features = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        features = features.float()
        if self._feature_tail is not None and tuple(features.shape[1:]) != self._feature_tail:
            raise ValueError(
                f"Feature shape mismatch: detector was fitted on samples of shape "
                f"{self._feature_tail} but received {tuple(features.shape[1:])}. "
                f"Use the same hook layer / preprocessing for calibration and detection."
            )
        return features

    @staticmethod
    def _parse_percentile(percentile) -> float:
        if isinstance(percentile, str):
            p = percentile.strip().lower().lstrip("p")
            try:
                return float(p)
            except ValueError:
                raise ValueError(f"Invalid percentile specification: {percentile!r}")
        return float(percentile)

    def _class_threshold(self, class_id: int, percentile=None) -> float:
        base = None
        if percentile is None:
            base = self.thresholds.get(class_id)
        else:
            vs = self.val_scores.get(class_id)
            if vs is not None and len(vs) > 0:
                p = self._parse_percentile(percentile)
                base = max(float(np.percentile(vs, p)), self.min_threshold)
        if base is None:
            base = self.global_threshold
        return float(base)

    def _score_by_assignment(
        self,
        features: torch.Tensor,
        class_ids: np.ndarray,
        chunk_size: int = 256,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Scores each sample against the profile of its assigned class."""
        n = len(class_ids)
        scores = np.zeros(n, dtype=np.float64)
        has_profile = np.zeros(n, dtype=bool)

        total_chunks = max((n + chunk_size - 1) // chunk_size, 1)
        missing = set()

        for chunk_no, start in enumerate(range(0, n, chunk_size), start=1):
            end = min(start + chunk_size, n)
            if verbose:
                print(
                    f"\rScoring chunk {chunk_no}/{total_chunks} [samples {start}:{end}]",
                    end="", flush=True,
                )

            chunk = features[start:end]
            chunk_classes = class_ids[start:end]

            for class_id in np.unique(chunk_classes):
                class_id = int(class_id)
                local = np.where(chunk_classes == class_id)[0]
                if len(local) == 0:
                    continue
                if class_id not in self.profiles:
                    missing.add(class_id)
                    continue

                sel = torch.as_tensor(local, dtype=torch.long)
                scores[start + local] = self.profiles[class_id].deviation(chunk[sel])
                has_profile[start + local] = True

        if verbose:
            print(flush=True)
        if missing:
            warnings.warn(
                f"No clean profile for classes {sorted(missing)}; samples assigned to "
                f"them get score 0 and are never flagged. Provide clean calibration "
                f"samples for these classes.",
                RuntimeWarning,
            )
        return scores, has_profile

    def _assignments(self, labels, predictions, n_features: int) -> np.ndarray:
        if predictions is not None:
            class_ids = _as_numpy(predictions)
        elif labels is not None:
            class_ids = _as_numpy(labels)
        else:
            raise ValueError("Either predictions or labels must be provided.")
        class_ids = np.asarray(class_ids).reshape(-1).astype(np.int64)
        if len(class_ids) != n_features:
            raise ValueError(
                f"Number of labels/predictions ({len(class_ids)}) does not match "
                f"number of feature samples ({n_features})."
            )
        return class_ids

    # ------------------------------------------------------------------
    # BaseDetector Interface: fit(), score(), flagged()
    # ------------------------------------------------------------------

    def fit(
        self,
        clean_features: Union[torch.Tensor, np.ndarray],
        clean_labels: Union[torch.Tensor, np.ndarray],
    ):
        """
        BaseDetector interface implementation.
        Calibrates class-conditional profiles from clean data. Per-class
        thresholds come from k-fold cross-fitted validation scores, so every
        clean sample contributes to the threshold estimate.
        """
        if not torch.is_tensor(clean_features):
            clean_features = torch.as_tensor(np.asarray(clean_features), dtype=torch.float32)
        clean_features = clean_features.float()
        clean_labels = np.asarray(_as_numpy(clean_labels)).reshape(-1).astype(np.int64)

        if clean_features.shape[0] != len(clean_labels):
            raise ValueError(
                f"clean_features ({clean_features.shape[0]}) and clean_labels "
                f"({len(clean_labels)}) must have the same length."
            )

        self._feature_tail = tuple(clean_features.shape[1:])
        self.profiles, self.thresholds, self.val_scores = {}, {}, {}
        self.clean_features_per_class = {}

        rng = np.random.default_rng(self.seed)
        all_val_scores: List[np.ndarray] = []
        skipped = []

        for class_id in range(self.num_classes):
            indices = np.where(clean_labels == class_id)[0]
            if len(indices) < 4:
                skipped.append(class_id)
                continue

            if self.clean_data_perclass and len(indices) > self.clean_data_perclass:
                indices = rng.choice(indices, size=int(self.clean_data_perclass), replace=False)

            class_feats = clean_features[torch.as_tensor(indices, dtype=torch.long)]
            n = class_feats.shape[0]

            profile = GramFeatureProfile(
                orders=tuple(self.orders), k=self.k, max_channels=self.max_channels
            )
            grams = profile.compute_grams(class_feats)

            # Cross-fitted validation scores.
            n_folds = max(2, min(self.cv_folds, n // 2))
            perm = rng.permutation(n)
            folds = np.array_split(perm, n_folds)
            fold_scores = []
            for f in range(n_folds):
                held = folds[f]
                train = np.concatenate([folds[g] for g in range(n_folds) if g != f])
                if len(train) < 2 or len(held) == 0:
                    continue
                t_idx = torch.as_tensor(train, dtype=torch.long)
                h_idx = torch.as_tensor(held, dtype=torch.long)

                tmp = GramFeatureProfile(
                    orders=tuple(self.orders), k=self.k, max_channels=self.max_channels
                )
                tmp.calibrate_from_grams({o: grams[o][t_idx] for o in self.orders})
                fold_scores.append(
                    tmp.deviation_from_grams({o: grams[o][h_idx] for o in self.orders})
                )

            val = np.concatenate(fold_scores)
            thresh = max(float(np.percentile(val, self.threshold_percentile)), self.min_threshold)

            # Final profile uses all available clean samples of the class.
            profile.calibrate_from_grams(grams)

            self.profiles[class_id] = profile
            self.thresholds[class_id] = thresh
            self.val_scores[class_id] = val
            self.clean_features_per_class[class_id] = self._pool(class_feats).cpu()
            all_val_scores.append(val)

        if not self.profiles:
            raise RuntimeError("No class profiles could be calibrated. Insufficient clean data.")

        if skipped:
            warnings.warn(
                f"Classes {skipped} have fewer than 4 clean samples and were not calibrated.",
                RuntimeWarning,
            )

        self.global_threshold = max(
            float(np.percentile(np.concatenate(all_val_scores), self.threshold_percentile)),
            self.min_threshold,
        )
        return self

    def calibrate(self, clean_features, clean_labels):
        """Extended alias for fit()."""
        return self.fit(clean_features, clean_labels)

    def score(
        self,
        features: Union[torch.Tensor, np.ndarray],
        labels: Union[torch.Tensor, np.ndarray],
    ) -> np.ndarray:
        """
        BaseDetector interface implementation.
        Returns per-sample anomaly scores (higher = more suspicious).
        """
        if not self.profiles:
            raise RuntimeError("Call fit() before score().")

        features = self._to_features(features)
        class_ids = self._assignments(labels, None, features.shape[0])
        scores, _ = self._score_by_assignment(features, class_ids)
        return scores

    def flagged(
        self,
        features: Union[torch.Tensor, np.ndarray],
        labels: Union[torch.Tensor, np.ndarray],
        percentile: Optional[str] = None,
    ) -> np.ndarray:
        """
        BaseDetector helper: boolean array of flagged samples.
        percentile=None uses the thresholds computed in fit() (at
        `threshold_percentile`); e.g. "p99" re-derives them from the stored
        clean validation scores.
        """
        if not self.profiles:
            raise RuntimeError("Call fit() before flagged().")

        features = self._to_features(features)
        class_ids = self._assignments(labels, None, features.shape[0])
        scores, has_profile = self._score_by_assignment(features, class_ids)

        flags = np.zeros(len(class_ids), dtype=bool)
        for class_id in np.unique(class_ids):
            class_id = int(class_id)
            mask = (class_ids == class_id) & has_profile
            if not mask.any():
                continue
            flags[mask] = scores[mask] > self._class_threshold(class_id, percentile)
        return flags

    # ------------------------------------------------------------------
    # High-level Detection with Model-level Anomaly Index (J*)
    # ------------------------------------------------------------------

    def detect(
        self,
        features: Union[torch.Tensor, np.ndarray],
        labels: Optional[Union[torch.Tensor, np.ndarray]] = None,
        predictions: Optional[Union[torch.Tensor, np.ndarray]] = None,
        chunk_size: int = 256,
        verbose: bool = True,
    ) -> BeatrixResult:
        """
        Beatrix detection on a (cached) feature set.

        1. Scores every sample against the clean profile of its assigned class
           (predicted class if given, else label), in chunks.
        2. Computes ONE statistic J_c per class (same definition for all classes):
             'deviation': mean over the class's samples of
                          min(score / class_threshold, ratio_cap)
             'kmmd'     : unbiased MMD^2 between equal-size subsamples of the
                          test features assigned to the class and the clean
                          reference features of that class
        3. J*_c = (J_c - median_J) / max(1.4826 * MAD_J, 0.1 * level)   (one-sided)
        4. Backdoored iff max_c J*_c >= anomaly_threshold.
        """
        if not self.profiles:
            raise RuntimeError("Call calibrate() or fit() before detect().")

        features = self._to_features(features)
        n = features.shape[0]
        class_ids = self._assignments(labels, predictions, n)

        def log(*a):
            if verbose:
                print(*a, flush=True)

        log()
        log("Starting chunked Beatrix detection...")
        log(f"Total samples : {n}")
        log(f"Feature shape : {tuple(features.shape)}")
        log(f"Chunk size    : {chunk_size}")
        log(f"J* statistic  : {self.j_statistic}")

        # --------------------------------------------------------------
        # 1. PER-SAMPLE SCORING
        # --------------------------------------------------------------
        scores, has_profile = self._score_by_assignment(
            features, class_ids, chunk_size=chunk_size, verbose=verbose
        )

        used_thresholds = np.zeros(n, dtype=np.float64)
        flags = np.zeros(n, dtype=bool)
        for class_id in np.unique(class_ids):
            class_id = int(class_id)
            mask = (class_ids == class_id) & has_profile
            if not mask.any():
                continue
            thr = self._class_threshold(class_id)
            used_thresholds[mask] = thr
            flags[mask] = scores[mask] > thr

        log("Per-sample Gramian scoring complete.")

        # --------------------------------------------------------------
        # 2. ONE STATISTIC PER CLASS
        # --------------------------------------------------------------
        log("Calculating model-level anomaly indices...")

        rng = np.random.default_rng(self.seed)
        j_raw: Dict[int, float] = {}
        skipped: List[int] = []

        for class_id in range(self.num_classes):
            idx = np.where(class_ids == class_id)[0]
            if class_id not in self.profiles or len(idx) < self.min_class_samples:
                skipped.append(class_id)
                continue

            if self.j_statistic == "deviation":
                thr = max(self._class_threshold(class_id), self.min_threshold)
                ratio = np.minimum(scores[idx] / thr, self.ratio_cap)
                j_raw[class_id] = float(np.mean(ratio))
            else:
                ref = self.clean_features_per_class[class_id]
                s = min(len(idx), len(ref), self.max_kmmd_samples)
                if s < 4:
                    skipped.append(class_id)
                    continue
                test_sel = rng.choice(idx, size=s, replace=False)
                ref_sel = rng.choice(len(ref), size=s, replace=False)
                test_pooled = self._pool(features[torch.as_tensor(test_sel, dtype=torch.long)])
                ref_pooled = ref[torch.as_tensor(ref_sel, dtype=torch.long)]
                j_raw[class_id] = mmd2_unbiased(test_pooled, ref_pooled)

        valid = sorted(j_raw.keys())

        # --------------------------------------------------------------
        # 3. MAD-BASED, ONE-SIDED J*
        # --------------------------------------------------------------
        class_anomaly_indices: Dict[int, float] = {c: 0.0 for c in range(self.num_classes)}
        metrics: dict = {
            "j_statistic": self.j_statistic,
            "class_statistic": {int(c): float(v) for c, v in j_raw.items()},
            "skipped_classes": [int(c) for c in skipped],
            "num_valid_classes": len(valid),
        }

        if len(valid) < 3:
            warnings.warn(
                f"Only {len(valid)} class(es) have enough samples (>= {self.min_class_samples}) "
                f"for a model-level anomaly index (need >= 3). Decision is INCONCLUSIVE.",
                RuntimeWarning,
            )
            is_backdoored = False
            decision = "INCONCLUSIVE"
            max_anomaly_index = 0.0
            suspected_target = None
            norm_score = 0.5
        else:
            j = np.array([j_raw[c] for c in valid], dtype=np.float64)
            med = float(np.median(j))
            mad = float(np.median(np.abs(j - med)))
            level = max(abs(med), float(np.mean(np.abs(j))))
            scale = max(1.4826 * mad, 0.1 * level, 1e-8)

            j_star = (j - med) / scale          # one-sided: high = suspicious

            for c, z in zip(valid, j_star):
                class_anomaly_indices[int(c)] = float(z)

            best = int(np.argmax(j_star))
            max_anomaly_index = float(j_star[best])
            suspected_target = int(valid[best])

            is_backdoored = bool(max_anomaly_index >= self.anomaly_threshold)
            decision = "BACKDOOR" if is_backdoored else "CLEAN"

            x = np.clip(-1.5 * (max_anomaly_index - self.anomaly_threshold), -50.0, 50.0)
            norm_score = float(1.0 / (1.0 + np.exp(x)))

            metrics.update(
                {"median_statistic": med, "mad_statistic": mad, "scale": float(scale)}
            )

        backdoor_pct = float(flags.mean() * 100.0) if n else 0.0
        covered = used_thresholds[has_profile]
        avg_thresh = float(covered.mean()) if covered.size else 0.0

        log()
        log("Beatrix detection complete.")
        log(f"Maximum J*       : {max_anomaly_index:.4f}")
        log(f"Threshold        : {self.anomaly_threshold:.4f}")
        log(f"Decision         : {decision}")
        log(f"Suspected target : {suspected_target if is_backdoored else 'None'}")
        log(f"Flagged samples  : {int(flags.sum())}/{n} ({backdoor_pct:.2f}%)")

        # --------------------------------------------------------------
        # 4. RESULT
        # --------------------------------------------------------------
        if labels is not None:
            true_labels = np.asarray(_as_numpy(labels)).reshape(-1)
        else:
            true_labels = np.full(n, -1)

        return BeatrixResult(
            is_backdoored=is_backdoored,
            decision=decision,
            score=norm_score,
            suspected_target_class=suspected_target if is_backdoored else None,
            anomaly_index=max_anomaly_index,
            class_anomaly_indices=class_anomaly_indices,
            scores=scores,
            flags=flags,
            backdoor_percentage=backdoor_pct,
            threshold=avg_thresh,
            predictions=class_ids,
            true_labels=true_labels,
            metrics=metrics,
        )