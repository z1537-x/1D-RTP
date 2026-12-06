"""Exact small-rate coefficients and global boundary equations for Milestone 3."""

import sympy as sp

from .rtp_free import occupation_series


MODES = sp.Matrix([[1, 1], [1, -1]])


def rate_coefficients(kernels, mean_wait, memory, p0=sp.S.Half):
    """Return (T0,c1,c2,c3) at x0=xr, holding the waiting law fixed in r.

    Kernels are the Taylor coefficients H_0 through H_3 in the mode basis.
    The exit matrix has mode eigenvalues 1 and memory.
    """
    transition = sp.diag(1, memory)
    unit = sp.Matrix([1, 0])
    initial = sp.Matrix([[1, 2 * p0 - 1]])
    active = []
    for n, kernel in enumerate(kernels):
        term = kernel * unit
        for j in range(n):
            term += kernels[j] * transition * active[n - 1 - j]
        active.append(term)
    return [(initial * (term + (mean_wait * active[n - 1] if n else sp.zeros(2, 1))))[0]
            for n, term in enumerate(active)]


def free_cost(kernel, r, memory):
    """MFPT at x0=xr, p0=1/2, with the wait cost factored out."""
    a, b, c, d = kernel
    numerator = a * (1 - r * memory * d) + r * memory * b * c
    denominator = (1 - r * a) * (1 - r * memory * d) - r**2 * memory * b * c
    return numerator / denominator


def exact_mfpt(geometry, x, r, v, gamma, L, mean_wait, memory):
    """Symmetric initial direction and x0=xr; valid at all nonnegative r."""
    r = sp.sympify(r)
    if r.is_zero:
        return next(occupation_series(geometry, 0, x, v, gamma, L))[0, 0]
    kernel = bounded_modal_kernel(geometry, x, r, v, gamma, L)
    return (1 + r * mean_wait) * free_cost(kernel, r, memory)


def critical_wait(rate, free_mfpt, zero_reset_mfpt):
    """Wait threshold at a positive rate and fixed memory eigenvalue."""
    return (zero_reset_mfpt / free_mfpt - 1) / rate


def bounded_modal_kernel(geometry, x, r, v, gamma, L):
    """Hyperbolic form of the exact bounded resolvent in direction modes."""
    x, r, v, gamma, L = map(sp.sympify, (x, r, v, gamma, L))
    k = sp.sqrt(r * (r + 2 * gamma)) / v

    def hyperbolic(distance):
        return sp.cosh(k * distance), sp.sinh(k * distance) / (v * k)

    if geometry == "absorbing":
        wall_cosh, wall_sinh = hyperbolic(L / 2)
        cosh, sinh = hyperbolic(L / 2 - x)
        even = wall_cosh + r * wall_sinh
        odd = wall_cosh + (r + 2 * gamma) * wall_sinh
        return sp.Matrix([[(1 - cosh / even) / r, sinh / odd],
                          [sinh / even, (1 - cosh / odd) / (r + 2 * gamma)]])
    if geometry == "reflecting":
        wall_cosh, wall_sinh = hyperbolic(L)
        cosh, sinh = hyperbolic(L - x)
        even = wall_cosh + r * wall_sinh
        odd = (wall_sinh + (wall_cosh - 1) / (r + 2 * gamma)) / even
        return sp.Matrix([[(1 - cosh / even) / r, sinh - odd * cosh],
                          [sinh / even, (1 - cosh) / (r + 2 * gamma) + r * odd * sinh]])
    raise ValueError("A bounded geometry is required")
