"""Object-level distribution-free Conformal Risk Control and Online Domain-Shift Guard.

Operationalizes the object-level conformal finding in docs/visef/kien_truc.md:
  - Image-level conformal calibration treats correlated frames/views of one physical object as
    independent samples, causing empirical miss rates to exceed the target alpha (5.3-5.7% > 5%).
  - Object-level conformal calibration computes the worst-case nonconformity score per physical
    object instance: s_j = max_{i in object j} (1 - P(unsafe | x_i)), guaranteeing that new
    unsafe objects are missed at rate <= alpha in finite samples (and with PAC confidence >= 1-delta
    when `delta` is set via exact Clopper-Pearson binomial tail bounds).
  - OnlineConformalMonitor tracks sliding-window predictive entropy against the calibration baseline
    and conservatively tightens the safe-pass gate under real-world webcam domain shift (dim light,
    motion blur, unseen household items), routing uncertain frames to 'uncertain' instead of 'safe'.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


def _log_binom_pmf(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log(1.0 - p))


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) <= k), exact without scipy."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    terms = [_log_binom_pmf(n, i, p) for i in range(k + 1)]
    m = max(terms)
    if not math.isfinite(m):
        return 0.0
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def pac_order_index(n: int, alpha: float, delta: float) -> int:
    """Smallest 1-indexed order statistic k in {1..n} such that P(Bin(n, alpha) <= n - k) <= delta.

    Guarantees with probability >= 1 - delta over calibration draws that the test miss rate is <= alpha.
    Returns n (most conservative) when n is too small to satisfy (alpha, delta) strictly.
    """
    if n <= 0:
        raise ValueError('need at least 1 calibration object')
    for k in range(1, n + 1):
        allowed_misses = n - k
        if _binom_cdf(allowed_misses, n, alpha) <= delta:
            return k
    return n


@dataclass
class ObjectConformalGate:
    """Distribution-free object-level safety gate: only passes 'safe' when P(unsafe) < safe_pass_max."""

    alpha: float
    delta: float | None
    n_unsafe_objects: int
    quantile_score: float       # q_hat on nonconformity s = 1 - p_unsafe
    safe_pass_max: float        # 1 - q_hat: object may be declared safe ONLY if p_unsafe < safe_pass_max
    danger_min: float = 0.60    # calibrated P(unsafe) threshold for direct 'unsafe'
    baseline_entropy: float = 0.35

    @classmethod
    def calibrate(
        cls,
        p_unsafe,
        y_unsafe,
        object_ids,
        *,
        alpha: float = 0.05,
        delta: float | None = None,
        danger_min: float = 0.60,
    ) -> 'ObjectConformalGate':
        """Fit an object-level conformal threshold from calibration probabilities and object IDs."""
        if not 0.0 < alpha < 1.0:
            raise ValueError('alpha must be in (0, 1)')
        p = np.asarray(p_unsafe, dtype=float)
        y = np.asarray(y_unsafe, dtype=bool)
        ids = np.asarray(object_ids)
        if not (len(p) == len(y) == len(ids)):
            raise ValueError('p_unsafe, y_unsafe and object_ids must have equal length')

        # Worst-case nonconformity per unsafe physical object: s_j = max_{i in j} (1 - p_unsafe_i)
        worst_by_obj: dict = {}
        for pi, yi, oid in zip(p, y, ids):
            if not yi or not math.isfinite(pi):
                continue
            s = 1.0 - float(np.clip(pi, 0.0, 1.0))
            prev = worst_by_obj.get(oid)
            if prev is None or s > prev:
                worst_by_obj[oid] = s

        scores = np.sort(np.asarray(list(worst_by_obj.values()), dtype=float))
        n = len(scores)
        if n == 0:
            raise ValueError('no unsafe calibration objects provided')

        if delta is not None:
            k = pac_order_index(n, alpha, delta)
        else:
            k = min(n, int(math.ceil((n + 1) * (1.0 - alpha))))
        q_hat = float(scores[k - 1])
        safe_pass_max = max(0.0, min(1.0, 1.0 - q_hat))

        # Binary entropy baseline for OnlineConformalMonitor domain-shift detection
        pc = np.clip(p[np.isfinite(p)], 1e-6, 1.0 - 1e-6)
        ent = float(np.mean(-(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc)))) if len(pc) else 0.35

        return cls(
            alpha=float(alpha),
            delta=None if delta is None else float(delta),
            n_unsafe_objects=int(n),
            quantile_score=round(q_hat, 6),
            safe_pass_max=round(safe_pass_max, 6),
            danger_min=float(danger_min),
            baseline_entropy=round(ent, 6),
        )

    def decide(self, p_unsafe: float, *, shift_margin: float = 0.0) -> dict:
        """Return conformal safety decision ('unsafe' | 'uncertain' | 'safe') with effective threshold."""
        if not math.isfinite(p_unsafe):
            return dict(decision='uncertain', safe_allowed=False, effective_safe_max=self.safe_pass_max)
        p = float(np.clip(p_unsafe, 0.0, 1.0))
        eff_safe_max = max(0.0, self.safe_pass_max - max(0.0, float(shift_margin)))
        if p >= self.danger_min:
            return dict(decision='unsafe', safe_allowed=False, effective_safe_max=round(eff_safe_max, 6))
        if p < eff_safe_max:
            return dict(decision='safe', safe_allowed=True, effective_safe_max=round(eff_safe_max, 6))
        return dict(decision='uncertain', safe_allowed=False, effective_safe_max=round(eff_safe_max, 6))

    def to_json(self) -> dict:
        return dict(
            alpha=self.alpha, delta=self.delta, n_unsafe_objects=self.n_unsafe_objects,
            quantile_score=self.quantile_score, safe_pass_max=self.safe_pass_max,
            danger_min=self.danger_min, baseline_entropy=self.baseline_entropy,
        )

    def save(self, path: str | Path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path: str | Path) -> 'ObjectConformalGate':
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))


class OnlineConformalMonitor:
    """Adaptive Conformal Inference-inspired online domain-shift guard for live webcam streams.

    When live binary prediction entropy rises above the calibration baseline (e.g., dim evening
    lighting, motion blur, or unseen household items), smoothly tightens `safe_pass_max` so
    borderline objects become 'uncertain' rather than silently cleared as 'safe'.
    """

    def __init__(self, gate: ObjectConformalGate, *, window: int = 30, sensitivity: float = 0.25,
                 max_margin: float = 0.25):
        self.gate = gate
        self.window = max(5, int(window))
        self.sensitivity = float(sensitivity)
        self.max_margin = float(max_margin)
        self._entropies: deque[float] = deque(maxlen=self.window)

    def reset(self):
        self._entropies.clear()

    @property
    def mean_entropy(self) -> float:
        return float(sum(self._entropies) / len(self._entropies)) if self._entropies else self.gate.baseline_entropy

    @property
    def shift_margin(self) -> float:
        if len(self._entropies) < 5:
            return 0.0
        excess = max(0.0, self.mean_entropy - self.gate.baseline_entropy)
        return min(self.max_margin, self.sensitivity * excess)

    def update(self, p_unsafe: float) -> dict:
        if math.isfinite(p_unsafe):
            pc = min(1.0 - 1e-6, max(1e-6, float(p_unsafe)))
            ent = -(pc * math.log(pc) + (1.0 - pc) * math.log(1.0 - pc))
            self._entropies.append(ent)
        margin = self.shift_margin
        result = self.gate.decide(p_unsafe, shift_margin=margin)
        result.update(
            shift_margin=round(margin, 5),
            live_entropy=round(self.mean_entropy, 5),
            domain_shift_active=margin >= 0.03,
        )
        return result
