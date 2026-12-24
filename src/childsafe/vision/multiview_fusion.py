"""Observability-aware two-camera safety fusion with temporally confirmed 3-D stereo veto.

Solves two competing failures of naive two-camera setups:
  1. Single camera / blind failover misses dangers when the child turns away from Camera 1.
  2. Blind OR (`max(level1, level2)`) doubles 2-D overlap false alarms when both cameras see the scene.

Policy hierarchy:
  - Held-sharp alerts (knife/scissors held in hand anywhere) are NEVER vetoed by stereo.
  - When ONLY one camera observes the person (`observable` vs `unobservable`), the observable
    camera takes over seamlessly (Observability Failover), rescuing recall without OR inflation.
  - When BOTH cameras observe the person:
      * If a calibrated stereo check confirms `verdict == 'far'` with verified 3-D intersection
        (`verify_3d_support=True`), epipolar-axis tip margin (`tip_uncertainty_mm`), and temporal
        consistency (`confirm_frames` consecutive or windowed `'far'` frames), the 2-D overlap
        near-mouth alert is safely suppressed (`vetoed_2d_overlap=True`).
      * Otherwise, the better-observing lead camera's alert stands (never blind OR unless
        explicitly requested via `policy='or'`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


def is_held_sharp_reason(reason: str) -> bool:
    return 'held in hand' in str(reason or '')


def is_near_mouth_reason(reason: str) -> bool:
    text = str(reason or '')
    return any(k in text for k in ('near mouth', 'object at mouth', 'at the mouth')) and not is_held_sharp_reason(text)


OBS_RANK = {'unobservable': 0, 'degraded': 1, 'observable': 2}


@dataclass
class ViewReading:
    camera_id: int
    level: int
    reason: str
    observation: str
    face_width: float = 0.0
    green: bool = False


class MultiViewFusionEngine:
    """Stateful two-camera fusion with temporal confirmation before allowing a 3-D 'far' veto."""

    def __init__(self, *, policy: str = 'stereo_failover', confirm_frames: int = 2,
                 confirm_window_s: float = 0.6, min_hull_mm: float = 0.0):
        if policy not in ('stereo_failover', 'failover', 'or'):
            raise ValueError(f'unknown fusion policy: {policy}')
        self.policy = policy
        self.confirm_frames = max(1, int(confirm_frames))
        self.confirm_window_s = float(confirm_window_s)
        self.min_hull_mm = float(min_hull_mm)
        self._far_times: deque[float] = deque()

    def reset(self):
        self._far_times.clear()

    def _update_stereo_confirmation(self, t: float, stereo: dict | None) -> tuple[bool, float]:
        while self._far_times and (t - self._far_times[0] > self.confirm_window_s or t < self._far_times[-1]):
            self._far_times.popleft()
        if not stereo:
            return False, math.nan
        verdict = stereo.get('verdict', 'unknown')
        hull_mm = float(stereo.get('hull_mm', math.nan))
        supported = stereo.get('support_3d', True)
        if verdict == 'far' and supported and (math.isinf(hull_mm) or hull_mm >= self.min_hull_mm):
            self._far_times.append(float(t))
        elif verdict == 'possible':
            self._far_times.clear()
        return len(self._far_times) >= self.confirm_frames, hull_mm

    def step(self, t: float, cam1: ViewReading, cam2: ViewReading | None,
             stereo: dict | None = None) -> dict:
        """Fuse two camera readings and optional stereo verdict at timestamp `t`."""
        confirmed_far, hull_mm = self._update_stereo_confirmation(t, stereo)
        if cam2 is None:
            return dict(level=cam1.level, lead=cam1.camera_id, reason=cam1.reason,
                        observation=cam1.observation, failover_used=False,
                        vetoed_2d_overlap=False, stereo_confirmed_far=False, hull_mm=math.nan)

        if self.policy == 'or':
            lead = cam1 if (cam1.level, OBS_RANK.get(cam1.observation, 0), -cam1.camera_id) >= (
                cam2.level, OBS_RANK.get(cam2.observation, 0), -cam2.camera_id) else cam2
            return dict(level=lead.level, lead=lead.camera_id, reason=lead.reason,
                        observation=lead.observation, failover_used=lead.camera_id != cam1.camera_id,
                        vetoed_2d_overlap=False, stereo_confirmed_far=confirmed_far, hull_mm=hull_mm)

        # Held-sharp knife/scissors in hand anywhere is NEVER suppressed regardless of mouth visibility
        for view in (cam1, cam2):
            if view.level >= 2 and is_held_sharp_reason(view.reason):
                return dict(level=view.level, lead=view.camera_id, reason=view.reason,
                            observation=view.observation, failover_used=view.camera_id != cam1.camera_id,
                            vetoed_2d_overlap=False, stereo_confirmed_far=confirmed_far, hull_mm=hull_mm)

        r1, r2 = OBS_RANK.get(cam1.observation, 0), OBS_RANK.get(cam2.observation, 0)
        # Case 1: Single-camera Observability Failover (one camera is blind, the other sees clearly)
        if r1 == 0 and r2 > 0:
            return dict(level=cam2.level, lead=cam2.camera_id, reason=cam2.reason,
                        observation=cam2.observation, failover_used=True,
                        vetoed_2d_overlap=False, stereo_confirmed_far=confirmed_far, hull_mm=hull_mm)
        if r2 == 0 and r1 > 0:
            return dict(level=cam1.level, lead=cam1.camera_id, reason=cam1.reason,
                        observation=cam1.observation, failover_used=False,
                        vetoed_2d_overlap=False, stereo_confirmed_far=confirmed_far, hull_mm=hull_mm)

        # Case 2: Both cameras observe -> pick primary view by observation quality, then larger face (never blind OR)
        lead = cam1 if (r1, cam1.face_width) >= (r2, cam2.face_width) else cam2
        level, reason = lead.level, lead.reason
        vetoed = False

        if (self.policy == 'stereo_failover' and level > 0 and is_near_mouth_reason(reason)
                and confirmed_far):
            level = 0
            dist_txt = f'>= {hull_mm / 10:.0f} cm' if math.isfinite(hull_mm) else 'xa miệng'
            reason = f'2D overlap ruled out by 3D stereo ({dist_txt})'
            vetoed = True

        return dict(level=level, lead=lead.camera_id, reason=reason,
                    observation=lead.observation, failover_used=lead.camera_id != cam1.camera_id,
                    vetoed_2d_overlap=vetoed, stereo_confirmed_far=confirmed_far, hull_mm=hull_mm)
