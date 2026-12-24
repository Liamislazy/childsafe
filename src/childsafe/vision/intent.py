"""Is this hand (or held object) on its way to the mouth, and when will it arrive?

A bank of Kalman filters runs in mouth-centred coordinates, in face widths. Each filter is one explanation of
the motion: resting, wandering, or reaching for a goal with a given time left. Reaches follow the minimum-jerk
law of human arm movement (Flash & Hogan, 1985) written as feedback on the time left. Decoy goals beside and
above the mouth compete with it, so scratching an ear is explained by "ear", not by "mouth". Bayes' rule
weighs the explanations after every frame; the mass on "mouth, at most h seconds left" is the early warning.

Related: Bayesian intent prediction with bridging distributions (Ahmad et al., arXiv 1508.06115).
The motion settings are tuned on simulated movements only. This predicts motion in the image, not swallowing.
"""
from __future__ import annotations

import numpy as np
import torch

GOALS = np.array([[0., 0.], [-.85, -.35], [.85, -.35], [0., -1.1], [0., 1.5]])     # mouth, two sides, hair, chest
TIME_LEFT = np.arange(.15, 1.36, .15)
DEFAULTS = dict(rest_noise=.6, wander_noise=6., reach_noise=12., start_rate=.6, mouth_prior=.3, abandon_rate=.3,
                sensor_noise=.06)


class IntentFilter:
    """`batch` tracks with shared timestamps, for `sets` alternative settings at once (used for tuning).

    Live use: IntentFilter() on the CPU. Tuning passes tensors of length `sets` as settings and a GPU device.
    """

    def __init__(self, batch=1, device='cpu', dtype=torch.float64, **settings):
        kind = dict(device=device, dtype=dtype)
        values = {k: torch.as_tensor(v, **kind).reshape(-1) for k, v in {**DEFAULTS, **settings}.items()}
        self.sets = max(len(v) for v in values.values())
        self.s = {k: v.expand(self.sets) for k, v in values.items()}
        self.batch, self.kind = batch, kind
        self.n_goals, self.n_times = len(GOALS), len(TIME_LEFT)
        self.modes = 2 + self.n_goals * self.n_times
        self.soon = torch.as_tensor(TIME_LEFT, **kind)
        self._cache = {}
        self.reset()

    def reset(self):
        shape = (self.sets, self.batch, self.modes)
        self.weight = torch.zeros(shape, **self.kind)
        self.mean = torch.zeros((*shape, 3, 2), **self.kind)          # position, velocity, acceleration; x and y
        self.cov = torch.zeros((*shape, 3, 3), **self.kind)           # same for x and y
        self.started = torch.zeros(self.batch, dtype=torch.bool, device=self.kind['device'])

    def _model(self, dt):
        key = round(dt, 3)
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) > 200:                                    # live cameras: every gap is a little different
            self._cache.clear()
        s, m, t = self.s, self.modes, lambda x: torch.as_tensor(x, **self.kind)
        left = np.tile(TIME_LEFT, self.n_goals)
        a = np.zeros((m, 3, 3))
        a[:, 0, 1] = 1.
        a[0, 1, 1], a[1, 1, 1], a[:2, 2, 2] = -12., -1.2, -20.
        a[2:, 1, 2] = 1.
        a[2:, 2, 0], a[2:, 2, 1], a[2:, 2, 2] = -60 / left ** 3, -36 / left ** 2, -9 / left
        f = torch.linalg.matrix_exp(torch.as_tensor(a * dt))
        goal = np.zeros((m, 3, 2))
        goal[2:, 0] = np.repeat(GOALS, self.n_times, 0)
        shift = torch.as_tensor(goal) - f @ torch.as_tensor(goal)     # the goal is the fixed point of a reach
        push = np.array([dt * dt / 2, dt, 0.])
        size = torch.stack([s['rest_noise'], s['wander_noise']] + [s['reach_noise']] * (m - 2), 1)
        q = size[..., None, None] ** 2 * t(np.outer(push, push)) + 1e-6 * torch.eye(3, **self.kind)
        # how explanations turn into each other during dt
        move = torch.zeros((self.sets, m, m), **self.kind)
        start, quit_ = 1 - torch.exp(-s['start_rate'] * dt), 1 - torch.exp(-s['abandon_rate'] * dt)
        step, swap = min(dt / (TIME_LEFT[1] - TIME_LEFT[0]), 1.), 1 - float(np.exp(-1.5 * dt))
        late = t(np.r_[0., np.full(self.n_times - 1, 1 / (self.n_times - 1))])
        for g in range(self.n_goals):
            prior = s['mouth_prior'] if g == 0 else (1 - s['mouth_prior']) / (self.n_goals - 1)
            a_, b_ = 2 + g * self.n_times, 2 + (g + 1) * self.n_times
            move[:, :2, a_:b_] = ((start * prior)[:, None] * late)[:, None]
        for i, j in ((0, 1), (1, 0)):
            move[:, i, j], move[:, i, i] = (1 - start) * swap, (1 - start) * (1 - swap)
        for i in range(2, m):
            nearer = i - 1 if (i - 2) % self.n_times else 0          # a finished reach comes to rest
            move[:, i, nearer] += (1 - quit_) * step
            move[:, i, i] += (1 - quit_) * (1 - step)
            move[:, i, 1] += quit_
        self._cache[key] = t(f), t(shift), q[:, None], move[:, None]
        return self._cache[key]

    @torch.no_grad()
    def step(self, position, dt, mouth_aperture=None):
        """position: (batch, 2) from the mouth in face widths, nan when unseen. dt: seconds since the last call.

        Optional `mouth_aperture` (lip vertical gap / mouth corner width, Quinlan & Culham 2015):
        when finite, adds a Bayesian physiological likelihood update favoring mouth-directed reach modes
        when the mouth opens (> 0.20) and gently favoring decoy goals (ear/cheek/hair) when the mouth
        stays tightly closed (< 0.08).
        """
        z = torch.as_tensor(np.asarray(position, float) if not torch.is_tensor(position) else position, **self.kind)
        z = z.reshape(self.batch, 2)
        seen = torch.isfinite(z).all(1)
        z = torch.nan_to_num(z)
        new = seen & ~self.started
        if dt > 0 and bool(self.started.any()):
            f, shift, q, move = self._model(float(dt))
            joint = self.weight[..., None] * move                     # (..., from, to)
            w = joint.sum(-2)
            back = (joint / w.clamp_min(1e-30)[..., None, :]).transpose(-1, -2)
            mixed = (back @ self.mean.flatten(-2)).unflatten(-1, (3, 2))
            second = self.cov + self.mean @ self.mean.transpose(-1, -2) / 2     # average spread of the two axes
            cov = (back @ second.flatten(-2)).unflatten(-1, (3, 3)) - mixed @ mixed.transpose(-1, -2) / 2
            mean = f @ mixed + shift
            cov = f @ cov @ f.transpose(-1, -2) + q
            spread = cov[..., 0, 0] + self.s['sensor_noise'][:, None, None] ** 2
            error = z[:, None] - mean[..., 0, :]
            gain = cov[..., :, 0] / spread[..., None]
            # Student-t style tails: one bad landmark cannot rule out every explanation but one
            log = torch.log(w.clamp_min(1e-30)) - torch.log(spread) - 3 * torch.log1p((error ** 2).sum(-1) / spread / 4)
            if mouth_aperture is not None:
                ap = torch.as_tensor(np.asarray(mouth_aperture, float) if not torch.is_tensor(mouth_aperture)
                                     else mouth_aperture, **self.kind).reshape(self.batch)
                ap_ok = torch.isfinite(ap)
                if bool(ap_ok.any()):
                    ap_clean = torch.nan_to_num(ap, nan=0.14)
                    # Smooth log-likelihood shift on mouth-goal modes (2 : 2 + n_times)
                    open_boost = torch.clamp((ap_clean - 0.18) / 0.15, 0.0, 1.0) * 1.4
                    closed_pen = torch.clamp((0.09 - ap_clean) / 0.09, 0.0, 1.0) * 0.45
                    llr = torch.where(ap_ok, open_boost - closed_pen, torch.zeros_like(ap_clean))
                    log = log.clone()
                    log[:, :, 2:2 + self.n_times] = log[:, :, 2:2 + self.n_times] + llr[None, :, None]
            hit = seen[:, None]
            self.weight = torch.where(hit, torch.softmax(log, -1), w)
            hit = hit[..., None, None]
            self.mean = torch.where(hit, mean + gain[..., None] * error[..., None, :], mean)
            self.cov = torch.where(hit, cov - gain[..., None] * cov[..., 0, :][..., None, :], cov)
        if bool(new.any()):
            self.weight[:, new] = 0.
            self.weight[:, new, 0], self.weight[:, new, 1] = .7, .3
            self.mean[:, new] = 0.
            self.mean[:, new, :, 0] = z[new][:, None]
            first = torch.zeros((self.sets, 3, 3), **self.kind)
            first[:, 0, 0], first[:, 1, 1], first[:, 2, 2] = self.s['sensor_noise'] ** 2, .25, .25
            self.cov[:, new] = first[:, None, None].expand(-1, int(new.sum()), self.modes, -1, -1)
            self.started |= new
        return self

    def arriving(self, horizon=1.):
        """Probability of reaching the mouth within `horizon` seconds, shape (sets, batch)."""
        horizon = torch.as_tensor(horizon, **self.kind).reshape(-1, 1, 1)
        return (self.weight[..., 2:2 + self.n_times] * (self.soon <= horizon + 1e-6)).sum(-1)

    def goals(self):
        """Probability of each goal; the rest of the mass is resting or wandering."""
        return self.weight[..., 2:].unflatten(-1, (self.n_goals, self.n_times)).sum(-1)


def hand_offset(landmarks):
    """Nearest hand point relative to the mouth, in face widths; nan when the face or the hands are not seen."""
    if landmarks is None or landmarks.face is None or not landmarks.hands:
        return np.array([np.nan, np.nan])
    from childsafe.vision.geometry import face_measures
    face = face_measures(landmarks.face)
    points = np.concatenate([h[:, :2] for h in landmarks.hands]) - np.asarray(face['mouth'])[:2]
    return points[np.linalg.norm(points, axis=1).argmin()] / max(face['face_width'], 1e-6)


def scores(data, horizon=1.05, device='cpu', dtype=torch.float64, **settings):
    """Run whole recordings {t, track}. Returns (sets, time, tracks)."""
    track = torch.as_tensor(data['track'], device=device, dtype=dtype)
    f = IntentFilter(len(track), device, dtype, **settings)
    steps = np.diff(data['t'], prepend=data['t'][0])
    return torch.stack([f.step(track[:, i], steps[i]).arriving(horizon) for i in range(len(steps))], 1).cpu().numpy()
