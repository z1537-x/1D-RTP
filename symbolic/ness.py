"""Exact unbounded active and refractory probabilities and stationary law."""

import sympy as sp


def free_fourier_laplace(k, z, v, gamma):
    """Whole-line RTP propagator with spatial Fourier sign exp(i*k*x)."""
    plus = z + gamma - sp.I * v * k
    minus = z + gamma + sp.I * v * k
    return sp.Matrix([[minus, gamma], [gamma, plus]]) / (plus * minus - gamma**2)


def refractory_occupation_transform(wait_transform, s, gamma_ref=0):
    """Use gamma_ref=0 for Protocol A, whose flip occurs only at exit."""
    s = sp.sympify(s)
    total = (1 - wait_transform(s)) / s
    shifted = s + 2 * gamma_ref
    difference = (1 - wait_transform(shifted)) / shifted
    return sp.Matrix([[total + difference, total - difference],
                      [total - difference, total + difference]]) / 2


def phase_transforms(k, s, offset, r, v, gamma, p0, exit_transform, refractory_transform):
    """Return the active Fourier–Laplace row and refractory time Laplace row.

    The latter is the transform of the atom at the resetting position.
    Both matrix arguments use (entering direction, current or exit direction).
    """
    initial = sp.Matrix([[p0, 1 - p0]])
    even = sp.Matrix([[sp.S.Half, sp.S.Half]])
    odd = initial - even
    total = sum(exit_transform[0, :])
    difference = exit_transform[0, 0] - exit_transform[0, 1]
    entries = r * (even * active_mass_transform(s, r, total)
                   + odd / (s + r + 2 * gamma - r * difference))
    active = (sp.exp(sp.I * k * offset) * initial + entries * exit_transform) * (
        free_fourier_laplace(k, s + r, v, gamma)
    )
    return active, entries * refractory_transform


def active_mass_transform(s, r, wait_transform):
    """Time Laplace transform of the active probability from an active start."""
    return sp.S.One / (s + r * (1 - wait_transform))


def stationary_position(y, r, v, gamma, mean_wait):
    """Return (atom mass at y=0, unconditioned continuous density) for r > 0."""
    r, v, gamma, mean_wait = map(sp.sympify, (r, v, gamma, mean_wait))
    active = 1 / (1 + r * mean_wait)
    inverse_length = sp.sqrt(r * (r + 2 * gamma)) / v
    return 1 - active, active * inverse_length * sp.exp(-inverse_length * sp.Abs(y)) / 2


def stationary_moments(r, v, gamma, mean_wait):
    """Return the variance, fourth central moment, and Pearson kurtosis."""
    r, v, gamma, mean_wait = map(sp.sympify, (r, v, gamma, mean_wait))
    active = 1 / (1 + r * mean_wait)
    length_squared = v**2 / (r * (r + 2 * gamma))
    return 2 * active * length_squared, 24 * active * length_squared**2, 6 / active
