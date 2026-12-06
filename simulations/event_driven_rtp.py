"""Piecewise-ballistic RTP simulation with independent exponential event clocks."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numba import njit


GEOMETRIES = {"half_line": 0, "absorbing": 1, "reflecting": 2, "whole_line": 3}
LAWS = {"fixed": 0, "exponential": 1, "erlang2": 2, "gamma": 3, "lomax": 4}


@dataclass(frozen=True)
class RTP:
    geometry: str
    x0: float = 0.5
    xr: float = 0.5
    v: float = 1.0
    gamma: float = 1.0
    r: float = 1.0
    L: float = 1.0
    p0: float = 0.5
    protocol: str = "A"
    eta: float = 0.0
    gamma_ref: float = 0.0
    law: str = "fixed"
    wait: float = 0.0
    shape: float = 2.0

    def __post_init__(self):
        if self.geometry not in GEOMETRIES or self.protocol not in ("A", "B") or self.law not in LAWS:
            raise ValueError("Unknown geometry, direction protocol, or waiting-time law")
        values = (self.x0, self.xr, self.v, self.gamma, self.r, self.L, self.p0,
                  self.eta, self.gamma_ref, self.wait, self.shape)
        if not all(map(isfinite, values)) or self.v <= 0 or self.L <= 0 or self.shape <= 0:
            raise ValueError("All inputs must be finite, with positive speed, length and shape")
        if min(self.gamma, self.r, self.gamma_ref, self.wait) < 0:
            raise ValueError("Event rates and wait parameters must be nonnegative")
        if not (0 <= self.p0 <= 1 and 0 <= self.eta <= 1):
            raise ValueError("Direction probabilities must lie in [0, 1]")
        if self.geometry != "whole_line" and min(self.x0, self.xr) <= 0:
            raise ValueError("First-passage start and reset positions must lie inside the domain")
        if self.geometry in ("absorbing", "reflecting") and max(self.x0, self.xr) >= self.L:
            raise ValueError("First-passage positions must be strictly smaller than L")
        if self.law == "lomax" and self.wait == 0:
            raise ValueError("Lomax waiting requires a positive scale")

    def _arguments(self):
        return (self.v, self.gamma, self.r, self.L, GEOMETRIES[self.geometry], self.protocol == "B",
                self.eta, self.gamma_ref, LAWS[self.law], self.wait, self.shape)


@njit(nogil=True)
def _exponential(rate):
    return np.random.exponential(1.0 / rate) if rate > 0 else np.inf


@njit(nogil=True)
def _waiting_time(law, wait, shape):
    if law == 0 or wait == 0:
        return wait
    if law == 1:
        return np.random.exponential(wait)
    if law == 2:
        return np.random.gamma(2.0, wait / 2.0)
    if law == 3:
        return np.random.gamma(shape, wait / shape)
    return wait * np.expm1(-np.log1p(-np.random.random()) / shape)


@njit(nogil=True)
def _exit_direction(direction, active_ref, eta, gamma_ref, duration):
    # The same duration sets both the waiting cost and Protocol B's conditional flip.
    flip = -0.5 * np.expm1(-2 * gamma_ref * duration) if active_ref else eta
    if flip >= 1 or (flip > 0 and np.random.random() < flip):
        return -direction
    return direction


@njit(nogil=True)
def _initial_direction(p0):
    if p0 == 0:
        return -1
    if p0 == 1:
        return 1
    return 1 if np.random.random() < p0 else -1


@njit(nogil=True)
def _active_segment(position, direction, v, gamma, L, geometry, deadline):
    """Follow a single active stretch to absorption or a specified stopping clock."""
    elapsed = 0.0
    while True:
        tumble = _exponential(gamma)
        if direction < 0:
            wall = position / v
        elif geometry != 0:
            wall = (L - position) / v
        else:
            wall = np.inf
        if wall <= tumble and wall <= deadline:
            elapsed += wall
            if direction < 0 or geometry == 1:
                return elapsed, 0.0 if direction < 0 else L, direction, True
            position = L
            direction = -1
            deadline -= wall
        elif tumble < deadline:
            position += v * direction * tumble
            elapsed += tumble
            deadline -= tumble
            direction = -direction
        else:
            return elapsed + deadline, position + v * direction * deadline, direction, False


@njit(nogil=True)
def _first_passage(position, direction, xr, args, horizon):
    v, gamma, r, L, geometry, active_ref, eta, gamma_ref, law, wait, shape = args
    elapsed = 0.0
    while elapsed < horizon:
        reset = _exponential(r)
        remaining = horizon - elapsed
        duration, _, direction, absorbed = _active_segment(
            position, direction, v, gamma, L, geometry, min(reset, remaining))
        elapsed += duration
        if absorbed:
            return elapsed, True
        if reset >= remaining:
            return horizon, False
        pause = _waiting_time(law, wait, shape)
        if pause >= horizon - elapsed:
            return horizon, False
        elapsed += pause
        direction = _exit_direction(direction, active_ref, eta, gamma_ref, pause)
        position = xr
    return horizon, False


@njit(nogil=True)
def _first_passage_batch(x0, xr, p0, args, n, seed, horizon):
    np.random.seed(seed)
    times = np.empty(n)
    absorbed = np.empty(n, dtype=np.bool_)
    for i in range(n):
        times[i], absorbed[i] = _first_passage(x0, _initial_direction(p0), xr, args, horizon)
    return times, absorbed


@njit(nogil=True)
def _paired_batch(x0, xr, p0, args, n, seed):
    """Share the physical path up to the first reset when comparing r=0 to r>0."""
    np.random.seed(seed)
    v, gamma, r, L, geometry, active_ref, eta, gamma_ref, law, wait, shape = args
    samples = np.empty((n, 2))
    for i in range(n):
        start = _initial_direction(p0)
        reset = _exponential(r)
        elapsed, position, direction, absorbed = _active_segment(x0, start, v, gamma, L, geometry, reset)
        if absorbed:
            samples[i, 0] = elapsed
            samples[i, 1] = elapsed
        else:
            no_reset, _, _, _ = _active_segment(position, direction, v, gamma, L, geometry, np.inf)
            pause = _waiting_time(law, wait, shape)
            reentry = _exit_direction(direction, active_ref, eta, gamma_ref, pause)
            after_reset, _ = _first_passage(xr, reentry, xr, args, np.inf)
            samples[i, 0] = elapsed + no_reset
            samples[i, 1] = elapsed + pause + after_reset
    return samples


@njit(nogil=True)
def _stationary_batch(args, cycles, edges, n, seed):
    np.random.seed(seed)
    v, gamma, r, _, _, active_ref, eta, gamma_ref, law, wait, shape = args
    bins = len(edges) - 1
    samples = np.zeros((n, bins + 4))
    for i in range(n):
        # Uniform orientation is stationary at cycle entrances by spin symmetry.
        direction = _initial_direction(0.5)
        for _ in range(cycles):
            current = 0.0
            remaining = _exponential(r)
            samples[i, 0] += remaining
            while remaining > 0:
                tumble = _exponential(gamma)
                segment = min(tumble, remaining)
                end = current + v * direction * segment
                lo, hi = min(current, end), max(current, end)
                for j in range(bins):
                    distance = min(hi, edges[j + 1]) - max(lo, edges[j])
                    if distance > 0:
                        samples[i, j + 2] += distance / v
                a2, b2, ab = current * current, end * end, current * end
                samples[i, -2] += segment * (a2 + ab + b2) / 3.0
                samples[i, -1] += segment * (a2 * (a2 + ab) + ab * ab + b2 * (ab + b2)) / 5.0
                current = end
                remaining -= segment
                if remaining > 0:
                    direction = -direction
            pause = _waiting_time(law, wait, shape)
            samples[i, 0] += pause
            samples[i, 1] += pause
            direction = _exit_direction(direction, active_ref, eta, gamma_ref, pause)
    return samples


def sample_first_passage(model: RTP, n: int, seed: int, horizon: float = np.inf):
    """Return times and absorption flags; unabsorbed paths end at the horizon."""
    if model.geometry == "whole_line" or n < 1 or not horizon > 0:
        raise ValueError("Supply an absorbing geometry, positive path count and positive horizon")
    if horizon == np.inf and model.geometry == "half_line" and model.gamma == 0:
        no_flip = (model.eta == 0 if model.protocol == "A" else model.gamma_ref == 0 or model.wait == 0)
        if (model.r == 0 or no_flip) and model.p0 > 0:
            raise ValueError("Undirected ballistic escape requires a finite observation horizon")
    return _first_passage_batch(model.x0, model.xr, model.p0, model._arguments(), n, seed, horizon)


def sample_paired_rates(model: RTP, n: int, seed: int):
    """Return paired absorption times (zero reset, positive reset) on an interval."""
    if model.geometry not in ("absorbing", "reflecting") or model.r <= 0 or n < 1 or model.law == "lomax":
        raise ValueError("Paired rates require a finite interval, finite mean wait and r > 0")
    return _paired_batch(model.x0, model.xr, model.p0, model._arguments(), n, seed)


def sample_stationary_rewards(model: RTP, n: int, cycles: int, edges, seed: int):
    """Return independent clock, atom, bin and moment rewards per path."""
    edges = np.asarray(edges, dtype=np.float64)
    if model.geometry != "whole_line" or model.r <= 0 or n < 1 or cycles < 1:
        raise ValueError("Stationary simulation requires r > 0 and positive path and cycle counts")
    if (edges.ndim != 1 or len(edges) < 2 or edges[0] != -np.inf or edges[-1] != np.inf
            or not np.all(np.diff(edges) > 0)):
        raise ValueError("Bin edges must strictly increase from negative to positive infinity")
    if model.law == "lomax" and model.shape <= 1:
        raise ValueError("Finite-mean stationary time ratios require a finite mean wait")
    return _stationary_batch(model._arguments(), cycles, edges, n, seed)
