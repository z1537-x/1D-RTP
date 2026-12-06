"""Exact transforms and moments of the killed, reset-free RTP."""

import sympy as sp


def occupation_transform(geometry, x, z, v, gamma, L=None):
    """Rows start in (+,-); columns record the surviving direction at time t.

    The Laplace variable z, speed v, and tumbling rate gamma are positive.
    The finite geometries additionally require L > 0 and 0 <= x <= L.
    """
    x, z, v, gamma = map(sp.sympify, (x, z, v, gamma))
    scale = sp.sqrt(z * (z + 2 * gamma))
    decay = scale / v
    q = gamma / (z + gamma + scale)
    constant = sp.Matrix([[z + gamma, gamma], [gamma, z + gamma]]) / (
        z * (z + 2 * gamma)
    )
    plus, minus = constant[0, :], constant[1, :]
    left = sp.exp(-decay * x) * sp.Matrix([q, 1])
    if geometry == "half_line":
        return constant - left * minus

    right = sp.exp(-decay * (L - x)) * sp.Matrix([1, q])
    boundary_decay = sp.exp(-decay * L)
    overlap = q * boundary_decay
    if geometry == "absorbing":
        denominator = 1 - overlap**2
        left_row = (minus - overlap * plus) / denominator
        right_row = (plus - overlap * minus) / denominator
    elif geometry == "reflecting":
        difference = (scale + z) * sp.Matrix([[1, -1]]) / (2 * z * (z + 2 * gamma))
        denominator = 1 + overlap * boundary_decay
        left_row = (minus - overlap * difference) / denominator
        right_row = (difference + boundary_decay * minus) / denominator
    else:
        raise ValueError(f"Unknown first-passage geometry: {geometry}")
    return constant - left * left_row - right * right_row


def survival_transform(geometry, x, z, v, gamma, L=None):
    """Return the two reset-free Laplace survival transforms."""
    return occupation_transform(geometry, x, z, v, gamma, L) * sp.ones(2, 1)


def _bounded_poisson_modes(geometry, source_mean, source_difference, x, v, gamma, L):
    """Solve -generator times the two direction modes for a polynomial source."""
    difference_part = -sp.integrate(source_mean, (x, 0, x)) / v
    mean_part = sp.integrate(2 * gamma * difference_part - source_difference, (x, 0, x)) / v
    if geometry == "absorbing":
        offset = -(mean_part + difference_part).subs(x, L) / (2 + 2 * gamma * L / v)
    else:
        offset = -difference_part.subs(x, L)
    return (sp.expand(mean_part + (1 + 2 * gamma * x / v) * offset),
            sp.expand(difference_part + offset))


def occupation_series(geometry, order, x, v, gamma, L):
    """Coefficients of the killed resolvent in the mean/difference basis."""
    if geometry not in ("absorbing", "reflecting"):
        raise ValueError("The occupation series requires a bounded geometry")
    v, gamma, L = map(sp.sympify, (v, gamma, L))
    y = sp.Dummy("y", real=True)
    source = sp.eye(2)
    for _ in range(order + 1):
        coefficient = sp.Matrix.hstack(*[
            sp.Matrix(_bounded_poisson_modes(geometry, source[0, j], source[1, j], y, v, gamma, L))
            for j in range(2)
        ])
        yield coefficient.subs(y, x)
        source = -coefficient


def first_passage_moment(geometry, order, x, v, gamma, L=None):
    """Return the exact moments of order n for the two initial directions."""
    if order < 0:
        raise ValueError("Moment order must be nonnegative")
    if order == 0:
        return sp.ones(2, 1)
    if geometry == "half_line":
        return sp.Matrix([sp.oo, sp.oo])
    if geometry not in ("absorbing", "reflecting"):
        raise ValueError(f"Unknown first-passage geometry: {geometry}")

    v, gamma, L = map(sp.sympify, (v, gamma, L))
    y = sp.Dummy("y", real=True)
    mean, difference = sp.S.One, sp.S.Zero
    for n in range(1, order + 1):
        mean, difference = _bounded_poisson_modes(geometry, n * mean, n * difference, y, v, gamma, L)
    return sp.Matrix([mean + difference, mean - difference]).subs(y, x).applyfunc(sp.factor)
