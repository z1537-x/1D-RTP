"""Symbolic and interval checks for the Milestone 3 phase classification."""

import pytest
import sympy as sp

from .phase_certificate import SLICES, certify
from .phase_transitions import bounded_modal_kernel, critical_wait, free_cost, rate_coefficients
from .rtp_free import first_passage_moment, occupation_series


x, r, v, gamma, L = sp.symbols("x r v gamma L", positive=True)
memory, wait, p0 = sp.symbols("m d p_0", real=True)
e = sp.Matrix([1, 0])


def check_zero(expression):
    entries = list(expression) if isinstance(expression, sp.MatrixBase) else [expression]
    assert all(sp.simplify(entry) == 0 for entry in entries)


@pytest.mark.parametrize("geometry", ("absorbing", "reflecting"))
def test_hyperbolic_kernel_satisfies_exact_backward_problem(geometry):
    kernel = bounded_modal_kernel(geometry, x, r, v, gamma, L)
    generator = sp.Matrix([[0, v], [v, 0]]) * kernel.diff(x) - sp.diag(0, 2 * gamma) * kernel
    check_zero(r * kernel - generator - sp.eye(2))
    check_zero(sp.Matrix([[1, -1]]) * kernel.subs(x, 0))
    boundary = sp.Matrix([[1, 1]]) if geometry == "absorbing" else sp.Matrix([[0, 1]])
    check_zero(boundary * kernel.subs(x, L))


@pytest.mark.parametrize("geometry", ("absorbing", "reflecting"))
def test_occupation_coefficients_and_moments(geometry):
    source = sp.eye(2)
    kernels = list(occupation_series(geometry, 3, x, 1, gamma, 1))
    expected = ((sp.S.Half - x) / (1 + gamma), sp.S.Half - x) if geometry == "absorbing" else (-x, 1 - x)
    check_zero(kernels[0][0, 1] - expected[0])
    check_zero(kernels[0][1, 0] - expected[1])
    for n, kernel in enumerate(kernels):
        generator = sp.Matrix([[0, 1], [1, 0]]) * kernel.diff(x) - sp.diag(0, 2 * gamma) * kernel
        check_zero(-generator - source)
        check_zero(sp.Matrix([[1, -1]]) * kernel.subs(x, 0))
        wall = sp.Matrix([[1, 1]]) if geometry == "absorbing" else sp.Matrix([[0, 1]])
        check_zero(wall * kernel.subs(x, 1))
        source = -kernel
        moments = first_passage_moment(geometry, n + 1, x, 1, gamma, 1)
        check_zero(kernel[0, 0] - (-1)**n * sum(moments) / (2 * sp.factorial(n + 1)))


def test_expansion_and_generalized_cv():
    kernels = [sp.Matrix(2, 2, sp.symbols(f"a{n} b{n} c{n} d{n}")) for n in range(4)]
    p = sp.Matrix([[1, 2 * p0 - 1]])
    switch = sp.diag(1, memory)
    z = sum((r**j * kernel for j, kernel in enumerate(kernels)), sp.zeros(2))
    reset = r * z * switch
    series = (1 + r * wait) * p * sum((reset**j for j in range(4)), sp.zeros(2)) * z * e
    expected = rate_coefficients(kernels, wait, memory, p0)
    polynomial = sp.Poly(sp.expand(series[0]), r)
    for n, coefficient in enumerate(expected):
        check_zero(coefficient - polynomial.nth(n))

    symmetric = rate_coefficients(kernels, wait, memory)
    t0, b0, c0, _ = kernels[0]
    cv_squared = -2 * kernels[1][0, 0] / t0**2 - 1
    check_zero(symmetric[1] - t0**2 / 2 * (1 + 2 * wait / t0 + 2 * memory * b0 * c0 / t0**2 - cv_squared))
    scalar = (1 + r * wait) * z[0, 0] / (1 - r * z[0, 0])
    series_without_memory = sp.series(scalar, r, 0, 4).removeO()
    for n, coefficient in enumerate(symmetric):
        check_zero(coefficient.subs(memory, 0) - series_without_memory.coeff(r, n))


def test_classical_brownian_interval_restart_threshold():
    epsilon, diffusion = sp.symbols("epsilon D", positive=True)
    speed = sp.sqrt(diffusion) / epsilon
    tumble = 1 / (2 * epsilon**2)
    kernels = list(occupation_series("absorbing", 1, x, speed, tumble, 1))
    _, c1 = rate_coefficients(kernels, 0, memory)
    expected = x * (1 - x) * (5 * x * (1 - x) - 1) / (24 * diffusion**2)
    check_zero(sp.limit(sp.cancel(c1), epsilon, 0, dir="+") - expected)


def test_full_mfpt_wait_envelope_and_memory_derivative():
    a, b, c, d, t0 = sp.symbols("A B C D T_0", real=True)
    kernel = sp.Matrix([[a, b], [c, d]])
    matrix = sp.eye(2) - r * kernel * sp.diag(1, memory)
    active = free_cost(kernel, r, memory)
    check_zero(active - (matrix.inv() * kernel * e)[0])
    check_zero(active.diff(memory) - r * b * c / matrix.det()**2)
    cap = critical_wait(r, active, t0)
    check_zero((1 + r * wait) * active - t0 - r * active * (wait - cap))
    check_zero(cap.diff(memory) + t0 * b * c / ((1 - r * memory * d) * a + r * memory * b * c)**2)

    cost = sp.Function("F")(r)
    total = (1 + r * wait) * cost
    at_stationary = -cost.diff(r) / (cost + r * cost.diff(r))
    check_zero(total.diff(r).subs(wait, at_stationary))
    check_zero(total.diff(r, 2).subs(wait, at_stationary) + (cost + r * cost.diff(r)) * at_stationary.diff(r))

    c1, c2, c3 = sp.symbols("c_1 c_2 c_3")
    landau = t0 + c1 * r + c2 * r**2 + c3 * r**3
    fold = {r: -c2 / (3 * c3), c1: c2**2 / (3 * c3)}
    coexist = {r: -c2 / (2 * c3), c1: c2**2 / (4 * c3)}
    check_zero(landau.diff(r).subs(fold))
    check_zero(landau.diff(r, 2).subs(fold))
    check_zero(landau.diff(r).subs(coexist))
    check_zero(landau.subs(coexist) - t0)


@pytest.mark.parametrize("geometry", ("absorbing", "reflecting"))
def test_entire_gap_certificate_identity(geometry):
    even, odd, cy, sy, ch, sh = sp.symbols("P Q C_y S_y C_h S_h")
    squared = r * (r + 2 * gamma)
    a, c = (1 - cy / even) / r, sy / even
    factor = r + 2 * gamma - r * memory
    if geometry == "absorbing":
        b, d = sy / odd, (1 - cy / odd) / (r + 2 * gamma)
        core = factor * odd
        numerator = core * (even - cy) + r * memory * (even * cy - 1)
    else:
        even = ch + r * sh
        a, c = (1 - cy / even) / r, sy / even
        odd_part = (sh + (ch - 1) / (r + 2 * gamma)) / even
        b, d = sy - odd_part * cy, (1 - cy) / (r + 2 * gamma) + r * odd_part * sy
        core = factor
        cx, sx = ch * cy - squared * sh * sy, sh * cy - ch * sy
        numerator = core * (even - cy) + r * memory * (cx + r * (sx + sy) - 1)
    denominator = core * cy + r * memory
    difference = r * denominator * free_cost(sp.Matrix([[a, b], [c, d]]), r, memory) - numerator
    polynomial = sp.Poly(sp.cancel(difference).as_numer_denom()[0], cy)
    assert polynomial.rem(sp.Poly(cy**2 - 1 - squared * sy**2, cy)).is_zero


@pytest.mark.parametrize("slice_", SLICES)
def test_tricritical_root_and_global_gap_certificate(slice_):
    _, wait_at_root, cubic, _, _, cutoff, intervals = certify(slice_)
    assert wait_at_root.a > 0 and cubic.a > 0
    assert cutoff > 0 and intervals > 0
