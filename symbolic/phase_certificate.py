"""Interval certificates for selected true tricritical points (v=L=1)."""

from dataclasses import dataclass
from math import factorial

import numpy as np
import sympy as sp
from mpmath import iv

from .phase_transitions import rate_coefficients
from .rtp_free import occupation_series


@dataclass(frozen=True)
class Slice:
    geometry: str
    gamma: str
    memory: str
    position_hint: str


SLICES = (
    Slice("absorbing", "1/10", "-1", "0.057514072203334"),
    Slice("absorbing", "3", "0", "0.065197400503745"),
    Slice("absorbing", "3", "1/10", "0.046589312470789"),
    Slice("reflecting", "3/2", "0", "0.130394801007490"),
    Slice("reflecting", "1", "3/10", "0.216106628759315"),
)


def precise(value):
    rational = sp.Rational(value)
    return iv.mpf(int(rational.p)) / int(rational.q)


def rational_interval(expression, arguments):
    numerator, denominator = sp.cancel(expression).as_numer_denom()

    def evaluate(polynomial):
        total = iv.mpf(0)
        for powers, coefficient in sp.Poly(polynomial, *arguments).terms():
            term = precise(coefficient)
            for symbol, power in zip(arguments, powers):
                term *= arguments[symbol] ** power
            total += term
        return total

    return evaluate(numerator) / evaluate(denominator)


class Series:
    """Polynomial in t=r/R with remainder bounded by error*t**4 on [0,1]."""

    def __init__(self, terms, error=0):
        self.terms = np.array(terms, dtype=object)
        self.error = iv.mpf(error)

    def __add__(self, other):
        result = np.full(max(len(self.terms), len(other.terms)), iv.mpf(0), dtype=object)
        result[:len(self.terms)] += self.terms
        result[:len(other.terms)] += other.terms
        return Series(result, self.error + other.error)

    def __sub__(self, other):
        return self + Series(-other.terms, other.error)

    def __mul__(self, other):
        error = (sum(abs(value) for value in self.terms) * other.error
                 + sum(abs(value) for value in other.terms) * self.error + self.error * other.error)
        return Series(np.convolve(self.terms, other.terms), error)


def hyperbolic_pair(rate, gamma, distance, order=104):
    """Enclose cosh(k*x) and sinh(k*x)/k as entire series in rate."""
    k_squared = np.array([iv.mpf(0), 2 * gamma * rate, rate**2], dtype=object)
    scale = k_squared * distance**2
    power = np.array([iv.mpf(1)], dtype=object)
    cosh = np.full(2 * order + 1, iv.mpf(0), dtype=object)
    sinh = cosh.copy()
    for n in range(order + 1):
        cosh[:len(power)] += power / factorial(2 * n)
        sinh[:len(power)] += (power / factorial(2 * n + 1)) * distance
        if n < order:
            power = np.convolve(power, scale)
    scaled = (rate * (rate + 2 * gamma) * distance**2).b
    n = order + 1
    ratio = scaled / ((2 * n + 1) * (2 * n + 2))
    if not ratio.b < 1:
        raise ArithmeticError("Increase the hyperbolic truncation order")
    cosh_error = scaled**n / factorial(2 * n) / (1 - ratio)
    sinh_error = distance.b * scaled**n / factorial(2 * n + 1) / (1 - ratio)
    return Series(cosh, cosh_error), Series(sinh, sinh_error)


def positive_gap(geometry, position, gamma, memory, wait, baseline):
    """Prove T(r)>T(0) for all r>0 at a point with c1=c2=0."""
    distance = position.a
    cutoff = 1
    while not ((iv.exp(cutoff * distance) - 1) / cutoff).a > baseline.b:
        cutoff += 1

    r = Series([iv.mpf(0), iv.mpf(cutoff)])
    one = Series([iv.mpf(1)])
    memory_rate = Series([iv.mpf(0), cutoff * memory])
    rate_factor = Series([2 * gamma, cutoff * (1 - memory)])
    wall = iv.mpf("0.5" if geometry == "absorbing" else 1)
    ch, sh = hyperbolic_pair(cutoff, gamma, wall)
    cy, sy = hyperbolic_pair(cutoff, gamma, wall - position)
    even = ch + r * sh
    if geometry == "absorbing":
        odd = ch + (r + Series([2 * gamma])) * sh
        core = rate_factor * odd
        numerator = core * (even - cy) + memory_rate * (even * cy - one)
    else:
        cx, sx = hyperbolic_pair(cutoff, gamma, position)
        core = rate_factor
        numerator = core * (even - cy) + memory_rate * (cx + r * (sx + sy) - one)
    denominator = core * cy + memory_rate
    gap = (one + Series([iv.mpf(0), cutoff * wait])) * numerator - r * Series([baseline]) * denominator

    # The four discarded coefficients vanish exactly by c1=c2=0 and the
    # definition of T0. Remainders begin beyond t**4 and retain their bound.
    if not all(value.a <= 0 <= value.b for value in gap.terms[:4]):
        raise ArithmeticError("Interval and symbolic low-order coefficients disagree")
    coefficient = list(reversed(gap.terms[4:]))
    if gap.terms[4].a > gap.error.b and all(value.a >= 0 for value in gap.terms[5:]):
        return cutoff, 1

    intervals = [(iv.mpf(0), iv.mpf(1), 0)]
    accepted = 0
    while intervals:
        left, right, depth = intervals.pop()
        interval = iv.mpf([left, right])
        value = iv.mpf(0)
        for term in coefficient:
            value = value * interval + term
        if value.a > gap.error.b:
            accepted += 1
            continue
        if depth == 20:
            raise ArithmeticError("Could not certify the sign of the MFPT gap")
        mid = (left + right) / 2
        intervals.extend(((left, mid, depth + 1), (mid, right, depth + 1)))
    return cutoff, accepted


def certify(slice_):
    iv.dps = 70
    x, m, tau = sp.symbols("x m tau")
    gamma = sp.Rational(slice_.gamma)
    memory = sp.Rational(slice_.memory)
    kernels = list(occupation_series(slice_.geometry, 3, x, 1, gamma, 1))
    t0, c1, c2, c3 = rate_coefficients(kernels, tau, m)
    local = sp.cancel(-c1.subs({tau: 0, m: memory}) / t0)
    equation = sp.Poly(sp.cancel(c2.subs({tau: local, m: memory})).as_numer_denom()[0], x)
    hint = sp.Rational(slice_.position_hint)
    bracket = (hint - sp.Rational(1, 10**12), hint + sp.Rational(1, 10**12))
    if equation.eval(bracket[0]) * equation.eval(bracket[1]) >= 0 or equation.count_roots(*bracket) != 1:
        raise ArithmeticError("Tricritical bracket does not isolate one sign-changing root")
    position = iv.mpf([precise(bracket[0]).a, precise(bracket[1]).b])
    wait = rational_interval(local, {x: position})
    arguments = {x: position, m: precise(memory), tau: wait}
    cubic = rational_interval(c3, arguments)
    baseline = rational_interval(t0, {x: position})
    if not (wait.a > 0 and cubic.a > 0):
        raise ArithmeticError("Tricritical root is outside the physical branch")

    def jacobian(wait_gradient):
        c1x, c1t, c1m = (rational_interval(c1.diff(parameter), arguments) for parameter in (x, tau, m))
        c2x, c2t, c2m = (rational_interval(c2.diff(parameter), arguments) for parameter in (x, tau, m))
        return c1x * (c2t + wait_gradient * c2m) - c2x * (c1t + wait_gradient * c1m)

    determinant = jacobian(0)
    if not (determinant.a > 0 or determinant.b < 0):
        raise ArithmeticError("Fixed-memory unfolding is singular")
    b_rates = {}
    if 0 < memory < 1:
        m_at_root = precise(memory)
        b_rates = {
            "fixed": -iv.log(m_at_root) / (2 * wait),
            "exponential": (1 / m_at_root - 1) / (2 * wait),
            "erlang2": (1 / iv.sqrt(m_at_root) - 1) / wait,
        }
        slopes = {"fixed": -2 * b_rates["fixed"] * m_at_root,
                  "exponential": -m_at_root * (1 - m_at_root) / wait,
                  "erlang2": -2 * m_at_root * (1 - iv.sqrt(m_at_root)) / wait}
        for law, slope in slopes.items():
            b_det = jacobian(slope)
            if not (b_det.a > 0 or b_det.b < 0):
                raise ArithmeticError(f"Fixed refractory rate for {law} has a singular unfolding")
    cutoff, intervals = positive_gap(slice_.geometry, position, precise(gamma), precise(memory), wait, baseline)
    return position, wait, cubic, determinant, b_rates, cutoff, intervals


if __name__ == "__main__":
    for specification in SLICES:
        position, wait, cubic, jacobian, b_rates, cutoff, intervals = certify(specification)
        centers = [float(value.mid) for value in (position, wait, cubic, jacobian)]
        rates = {law: float(value.mid) for law, value in b_rates.items()}
        print(specification, centers, rates, f"R={cutoff}, intervals={intervals}", flush=True)
