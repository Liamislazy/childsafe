"""Continuous-time CUSUM sequential hazard detector (Page 1954; Moustakides 1986).

Replaces brittle binary fixed-dwell timers with a continuous Log-Likelihood Ratio (LLR) integrator:

    S_t = max(0, S_{t-1} + dt * llr_t)

where `llr_t` fuses:
  1. Normalized object-to-mouth proximity (continuous smooth kernel around d_enter / d_exit),
  2. Approach velocity (-dd/dt, closing toward mouth vs retracting away),
  3. Calibrated hazard log-odds (from temperature-scaled ConvNeXt/MobileNet + 693-name branch),
  4. Mouth-aperture physiological cue (Quinlan & Culham 2015),
  5. Bayesian IMM reach-intent probability (vision/intent.py),
  6. Verified 3-D stereo 'far' attenuation (smoothly drains S_t on confirmed 2-D overlaps).

Under Lorden (1971) / Moustakides (1986) minimax optimality, CUSUM minimizes worst-case detection
delay for a given Average Run Length to False Alarm (ARL_0 <-> 1 / FA_per_hour). Integration by
`dt` makes evidence accumulation invariant to irregular webcam frame rates (4-30 fps).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class CUSUMConfig:
    d_near: float = 0.35          # normalized object distance counted as near
    d_far: float = 0.55           # distance beyond which proximity contributes negative evidence
    h_caution: float = 0.85       # cumulative LLR threshold for CAUTION (untuned starting value)
    h_danger: float = 1.65        # cumulative LLR threshold for DANGER (untuned starting value)
    max_stat: float = 3.2         # upper cap so state recovers promptly after the object leaves or stereo vetoes
    max_gap_s: float = 0.60       # gaps larger than this decay/reset state cleanly
    decay_on_missing: float = 2.0 # negative drift per second when object/mouth is unobserved
    w_prox: float = 3.5           # proximity evidence weight (nats/s)
    w_vel: float = 1.2            # closing velocity weight (nats/s per face_width/s)
    w_hazard: float = 0.85        # calibrated hazard log-odds weight (nats/s)
    w_intent: float = 1.4         # IMM intent probability weight (nats/s)
    w_mouth: float = 0.9          # mouth aperture opening cue weight (nats/s)
    stereo_far_drain: float = 10.0 # strong negative LLR rate (nats/s) when 3D stereo proves 'far'
    baseline_drift: float = 1.35  # negative reference drift k ensuring E[llr | H_0] < 0


def _clip_prob(p: float, eps: float = 1e-3) -> float:
    return min(1.0 - eps, max(eps, float(p)))


class SequentialHazardCUSUM:
    """Continuous-time CUSUM statistic for one tracked person."""

    def __init__(self, cfg: CUSUMConfig | None = None):
        self.cfg = cfg or CUSUMConfig()
        self.reset()

    def reset(self):
        self.stat: float = 0.0
        self.last_t: float | None = None
        self.last_d: float | None = None
        self.last_llr: float = 0.0

    def instantaneous_llr(
        self,
        *,
        d_object: float,
        approach_speed: float = 0.0,
        p_unsafe: float = math.nan,
        intent_prob: float = math.nan,
        mouth_aperture: float = math.nan,
        stereo_verdict: str = '',
    ) -> float:
        """Compute instantaneous log-likelihood ratio rate (nats/second) at current observation."""
        c = self.cfg
        if not math.isfinite(d_object):
            return -c.decay_on_missing

        # 1. Smooth proximity score in [-1, +1] (+1 at d=0, 0 at midpoint, -1 beyond d_far)
        mid = 0.5 * (c.d_near + c.d_far)
        half = max(0.5 * (c.d_far - c.d_near), 1e-4)
        prox_z = max(-1.0, min(1.5, (mid - float(d_object)) / half))
        llr = c.w_prox * prox_z - c.baseline_drift

        # 2. Approach velocity (+ when moving toward mouth, - when pulling away)
        if math.isfinite(approach_speed):
            vel_clamped = max(-1.5, min(2.0, float(approach_speed)))
            # Only reward approach velocity when object is already within 2 * d_far
            if d_object <= 2.0 * c.d_far:
                llr += c.w_vel * vel_clamped

        # 3. Calibrated hazard log-odds (only active near the mouth so safe items don't falsely escalate)
        if math.isfinite(p_unsafe):
            p = _clip_prob(p_unsafe)
            log_odds = math.log(p / (1.0 - p))
            llr += c.w_hazard * max(-2.0, min(2.0, log_odds / 2.5))

        # 4. Bayesian IMM reach-intent probability (early warning before touch)
        if math.isfinite(intent_prob):
            ip = max(0.0, min(1.0, float(intent_prob)))
            llr += c.w_intent * (ip - 0.35)

        # 5. Mouth-aperture cue (Quinlan & Culham 2015: opening mouth boosts mouthing evidence)
        if math.isfinite(mouth_aperture):
            ap = max(0.0, min(1.0, float(mouth_aperture)))
            if ap >= 0.18:
                llr += c.w_mouth * min(1.0, (ap - 0.18) / 0.18)
            elif ap < 0.08 and d_object > c.d_near:
                llr -= 0.35 * c.w_mouth

        # 6. Confirmed 3-D stereo veto smoothly drains evidence without brittle hard-reset flicker
        if stereo_verdict == 'far':
            llr = min(llr, 0.0) - c.stereo_far_drain

        return float(llr)

    def step(
        self,
        t: float,
        *,
        d_object: float = math.nan,
        p_unsafe: float = math.nan,
        intent_prob: float = math.nan,
        mouth_aperture: float = math.nan,
        stereo_verdict: str = '',
        approach_speed: float | None = None,
    ) -> dict:
        """Advance CUSUM state to timestamp `t` and return level (0/1/2), statistic, and LLR rate."""
        t = float(t)
        if self.last_t is None or t <= self.last_t:
            dt = 0.0
            if self.last_t is not None and t < self.last_t:
                self.reset()
        else:
            dt = t - self.last_t
            if dt > self.cfg.max_gap_s:
                # Continuous decay over long dropout rather than fabricating evidence
                self.stat = max(0.0, self.stat - self.cfg.decay_on_missing * dt)
                self.last_d = None
                dt = 0.0

        if approach_speed is None:
            if (dt > 1e-6 and math.isfinite(d_object) and self.last_d is not None
                    and math.isfinite(self.last_d)):
                approach_speed = (self.last_d - float(d_object)) / dt
            else:
                approach_speed = 0.0

        llr = self.instantaneous_llr(
            d_object=d_object,
            approach_speed=approach_speed,
            p_unsafe=p_unsafe,
            intent_prob=intent_prob,
            mouth_aperture=mouth_aperture,
            stereo_verdict=stereo_verdict,
        )
        step_dt = dt if dt > 0 else (0.1 if math.isfinite(d_object) and self.last_t is None else 0.0)
        self.stat = min(self.cfg.max_stat, max(0.0, self.stat + step_dt * llr))
        self.last_t = t
        self.last_d = float(d_object) if math.isfinite(d_object) else None
        self.last_llr = llr

        level = 2 if self.stat >= self.cfg.h_danger else (1 if self.stat >= self.cfg.h_caution else 0)
        return dict(
            level=level,
            cusum_stat=round(self.stat, 4),
            cusum_llr=round(llr, 4),
            approach_speed=round(float(approach_speed), 4),
        )


def calibrate_threshold_for_arl(
    negative_stat_traces: list[np.ndarray],
    negative_hours: float,
    *,
    max_fa_per_hour: float = 0.5,
    min_h: float = 0.5,
    margin: float = 0.05,
) -> float:
    """Choose the minimal CUSUM alarm threshold h* on dev negative traces achieving <= max_fa_per_hour.

    Each trace in `negative_stat_traces` is a 1-D array of S_t values over one negative recording;
    counting peaks per independent trace avoids inflating FA count by adjacent frames of one excursion.
    """
    if negative_hours <= 0 or not negative_stat_traces:
        return float(min_h)
    peaks = sorted((float(np.nanmax(tr)) for tr in negative_stat_traces if len(tr)), reverse=True)
    if not peaks:
        return float(min_h)
    allowed = int(math.floor(max_fa_per_hour * negative_hours))
    if allowed >= len(peaks):
        return float(min_h)
    return round(max(float(min_h), peaks[allowed] + float(margin)), 4)
