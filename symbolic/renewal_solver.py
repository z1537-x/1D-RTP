"""Explicit 2-by-2 renewal solution for both refractory protocols."""

import sympy as sp

from .rtp_free import first_passage_moment, occupation_transform


def protocol_a(wait_transform, s, eta):
    """Joint Laplace transform of the waiting time and exit direction."""
    return wait_transform(s) * sp.Matrix([[1 - eta, eta], [eta, 1 - eta]])


def protocol_b(wait_transform, s, gamma_ref):
    """Use the same waiting time in the Laplace weight and the flip probability."""
    total = wait_transform(s)
    difference = wait_transform(s + 2 * gamma_ref)
    return sp.Matrix([[total + difference, total - difference],
                      [total - difference, total + difference]]) / 2


def solve_continuation(continuation, cost):
    """Cramer's-rule solution of (I - continuation) q = cost."""
    matrix = sp.eye(2) - continuation
    a, b, c, d = matrix
    determinant = a * d - b * c
    return sp.Matrix([d * cost[0] - b * cost[1], a * cost[1] - c * cost[0]]) / determinant


def _solve_renewal(first_kernel, reset_kernel, r, wait_factor, exit_transform):
    ones = sp.ones(2, 1)
    cost = wait_factor * (reset_kernel * ones)
    at_reset = solve_continuation(r * (reset_kernel * exit_transform), cost)
    if first_kernel == reset_kernel:
        return at_reset
    return first_kernel * (wait_factor * ones + r * (exit_transform * at_reset))


def survival_transform(geometry, x0, xr, v, gamma, r, s, exit_transform, L=None):
    """Return the two Laplace survival transforms for s > 0 and r >= 0."""
    r, s = map(sp.sympify, (r, s))
    first = occupation_transform(geometry, x0, s + r, v, gamma, L)
    if r == 0:
        return first * sp.ones(2, 1)
    reset = first if x0 == xr else occupation_transform(geometry, xr, s + r, v, gamma, L)
    wait_transform = sum(exit_transform[0, :])
    return _solve_renewal(first, reset, r, 1 + r * (1 - wait_transform) / s, exit_transform)


def mfpt(geometry, x0, xr, v, gamma, r, mean_wait, exit_probabilities, L=None):
    """Return the two MFPTs using the exit transform evaluated at s = 0."""
    r, mean_wait = map(sp.sympify, (r, mean_wait))
    if r == 0:
        return first_passage_moment(geometry, 1, x0, v, gamma, L)
    if mean_wait == sp.oo:
        return sp.Matrix([sp.oo, sp.oo])
    first = occupation_transform(geometry, x0, r, v, gamma, L)
    reset = first if x0 == xr else occupation_transform(geometry, xr, r, v, gamma, L)
    return _solve_renewal(first, reset, r, 1 + r * mean_wait, exit_probabilities)


def average_initial_direction(values, p0):
    """Average directional survival or time without multiplying infinity by zero."""
    if values[0] == values[1]:
        return values[0]
    if p0 == 0:
        return values[1]
    if p0 == 1:
        return values[0]
    return p0 * values[0] + (1 - p0) * values[1]
