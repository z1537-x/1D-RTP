"""Exact regression checks for the first two README milestones."""

import pytest
import sympy as sp

from . import ness, renewal_solver as renewal, rtp_free
from .phase_transitions import bounded_modal_kernel


x, xr, L, v, gamma, r, s, z, D = sp.symbols("x x_r L v gamma r s z D", positive=True)
eta, p0 = sp.symbols("eta p_0", real=True)
mean_wait, gamma_ref = sp.symbols("mean_wait gamma_ref", nonnegative=True)
ones = sp.ones(2, 1)
geometries = ("half_line", "absorbing", "reflecting")


def assert_zero(expression):
    entries = list(expression) if isinstance(expression, sp.MatrixBase) else [expression]
    assert all(sp.simplify(entry) == 0 for entry in entries)


@pytest.mark.parametrize("geometry", geometries)
def test_killed_kernel_backward_equation(geometry):
    kernel = rtp_free.occupation_transform(geometry, x, z, v, gamma, L)
    flip = sp.Matrix([[0, 1], [1, 0]])
    velocity = sp.diag(v, -v)
    assert_zero(((z + gamma) * sp.eye(2) - gamma * flip) * kernel
                - velocity * kernel.diff(x) - sp.eye(2))
    assert_zero(kernel.subs(x, 0)[1, :])
    if geometry == "absorbing":
        assert_zero(kernel.subs(x, L)[0, :])
    if geometry == "reflecting":
        wall = kernel.subs(x, L)
        assert_zero(wall[0, :] - wall[1, :])
    if geometry == "half_line":
        far = kernel.applyfunc(lambda item: sp.limit(item, x, sp.oo))
        assert_zero(((z + gamma) * sp.eye(2) - gamma * flip) * far - sp.eye(2))

    scale = sp.sqrt(z * (z + 2 * gamma))
    ratio = gamma / (z + gamma + scale)
    left = sp.exp(-scale * x / v) * sp.Matrix([ratio, 1])
    right = sp.exp(-scale * (L - x) / v) * sp.Matrix([1, ratio])
    edge = sp.exp(-scale * L / v)
    hit = left
    if geometry == "absorbing":
        hit = (left + right) / (1 + ratio * edge)
    if geometry == "reflecting":
        hit = (left + edge * right) / (1 + ratio * edge**2)
    assert_zero(z * kernel * ones + hit - ones)


@pytest.mark.parametrize("geometry", ("absorbing", "reflecting"))
def test_bounded_reset_free_moments(geometry):
    previous = ones
    for n in range(1, 5):
        moment = rtp_free.first_passage_moment(geometry, n, x, v, gamma, L)
        generator = sp.diag(v, -v) * moment.diff(x) + gamma * (moment[::-1, :] - moment)
        assert_zero(generator + n * previous)
        assert_zero(moment[1].subs(x, 0))
        at_wall = moment.subs(x, L)
        assert_zero(at_wall[0] if geometry == "absorbing" else at_wall[0] - at_wall[1])
        previous = moment

    first = rtp_free.first_passage_moment(geometry, 1, x, v, gamma, L)
    right = L if geometry == "absorbing" else 2 * L
    expected = sp.Matrix([right - x, x]) / v + gamma * x * (right - x) * ones / v**2
    assert_zero(first - expected)
    e = sp.Symbol("epsilon", positive=True)
    limit = first.subs({v: sp.sqrt(D) / e, gamma: 1 / (2 * e**2)}).applyfunc(
        lambda entry: sp.limit(entry, e, 0, dir="+")
    )
    assert_zero(limit - x * (right - x) * ones / (2 * D))
    exact = rtp_free.first_passage_moment(geometry, 1, sp.Rational(1, 2), 1, 1, 1)
    assert not exact.atoms(sp.Float)


def test_half_line_free_kernel_matches_evans_majumdar_equations_80_to_83():
    scale = sp.sqrt(z * (z + 2 * gamma))
    decay = sp.exp(-scale * x / v)
    denominator = z * (z + 2 * gamma)
    survivor = 1 - decay
    # The paper writes final direction first. Transpose to (initial, final).
    published = sp.Matrix([
        [(z + gamma) * survivor + scale * decay, gamma * survivor],
        [-denominator / gamma + ((z + gamma)**2 * survivor
                                + (z + gamma) * scale * decay) / gamma,
         (z + gamma) * survivor],
    ]).T / denominator
    assert_zero(rtp_free.occupation_transform("half_line", x, z, v, gamma) - published)


def test_half_line_zero_wait_matches_published_renewal():
    a, b, c, d = sp.symbols("a b c d", positive=True)
    kernel = sp.Matrix([[a, b], [c, d]])
    flip = renewal.protocol_a(lambda _: sp.S.One, s, eta)
    backward = renewal._solve_renewal(kernel, kernel, r, 1, flip)
    # First direction is the final direction in the homogeneous forward renewal.
    forward = (sp.eye(2) - r * (flip * kernel).T).adjugate() * kernel.T * ones
    forward /= 2 * (sp.eye(2) - r * (flip * kernel).T).det()
    assert_zero(sum(backward) / 2 - sum(forward))
    assert renewal.protocol_b(lambda _: sp.S.One, s, gamma_ref) == sp.eye(2)


def test_protocol_exit_and_waiting_transforms():
    delay, mu = sp.symbols("tau_0 mu", positive=True)
    for wait in (lambda u: sp.exp(-u * delay), lambda u: mu / (mu + u),
                 lambda u: (mu / (mu + u))**2):
        a = renewal.protocol_a(wait, s, eta)
        b = renewal.protocol_b(wait, s, gamma_ref)
        assert_zero(a * ones - wait(s) * ones)
        assert_zero(b * ones - wait(s) * ones)
        assert_zero(b.subs(gamma_ref, 0) - a.subs(eta, 0))
        assert_zero(b[0, 0] - b[0, 1] - wait(s + 2 * gamma_ref))
        assert_zero(sp.limit((1 - wait(s)) / s, s, 0, dir="+") + sp.diff(wait(s), s).subs(s, 0))


def test_zero_mean_wait_limits_for_all_representative_laws():
    delay = sp.Symbol("delay", positive=True)
    for wait in (lambda u: sp.exp(-u * delay), lambda u: 1 / (1 + u * delay),
                 lambda u: (1 + u * delay / 2)**-2):
        h = (1 - wait(s)) / s
        assert_zero(sp.limit(h, delay, 0, dir="+"))
        a = renewal.protocol_a(wait, s, eta)
        b = renewal.protocol_b(wait, s, gamma_ref)
        assert_zero(a.applyfunc(lambda item: sp.limit(item, delay, 0, dir="+"))
                    - sp.Matrix([[1 - eta, eta], [eta, 1 - eta]]))
        assert_zero(b.applyfunc(lambda item: sp.limit(item, delay, 0, dir="+")) - sp.eye(2))


def test_explicit_renewal_identity_probabilities_and_mfpt_limit():
    h, w0, w1 = sp.symbols("h w_0 w_1", nonnegative=True)
    kernel = sp.Matrix(2, 2, sp.symbols("a b c d", positive=True))
    first = sp.Matrix(2, 2, sp.symbols("e f g j", positive=True))
    transition = sp.Matrix([[w0, w1], [w1, w0]])
    at_site = renewal._solve_renewal(kernel, kernel, r, 1 + r * h, transition)
    answer = renewal._solve_renewal(first, kernel, r, 1 + r * h, transition)
    assert_zero(at_site - (1 + r * h) * kernel * ones - r * kernel * transition * at_site)
    assert_zero(answer - (1 + r * h) * first * ones - r * first * transition * at_site)
    assert_zero(answer.subs(r, 0) - first * ones)

    off_plus, off_minus, gap_plus, gap_minus = sp.symbols("a_12 a_21 d_1 d_2", positive=True)
    matrix = sp.Matrix([[off_plus + gap_plus, -off_plus], [-off_minus, off_minus + gap_minus]])
    assert sp.expand(matrix.det()).is_positive
    assert all(entry.is_nonnegative for entry in matrix.adjugate())
    wait_transform = w0 + w1
    assert_zero((1 + r * (1 - wait_transform) / s) * ones
                + r * transition * ones / s - (1 + r / s) * ones)


@pytest.mark.parametrize("geometry", geometries)
def test_zero_reset_recovers_free_model(geometry):
    free = rtp_free.survival_transform(geometry, x, s, v, gamma, L)
    assert_zero(renewal.survival_transform(geometry, x, xr, v, gamma, 0, s, sp.eye(2), L) - free)
    result = renewal.mfpt(geometry, x, xr, v, gamma, 0, sp.oo, sp.eye(2), L)
    if geometry == "half_line":
        assert list(result) == [sp.oo, sp.oo]
        decay = sp.sqrt(z * (z + 2 * gamma)) / v
        assert sp.limit((1 - sp.exp(-decay * x)) / z, z, 0, dir="+") == sp.oo
    else:
        assert_zero(result - rtp_free.first_passage_moment(geometry, 1, x, v, gamma, L))
    assert renewal.average_initial_direction(sp.Matrix([sp.oo, sp.oo]), p0) == sp.oo


@pytest.mark.parametrize("geometry", ("absorbing", "reflecting"))
def test_bounded_zero_rate_resolvent_limit_matches_poisson_solution(geometry):
    modes = bounded_modal_kernel(geometry, x, r, v, gamma, L)
    zero_rate = modes.applyfunc(lambda item: sp.limit(item, r, 0, dir="+"))
    expected = next(rtp_free.occupation_series(geometry, 0, x, v, gamma, L))
    assert_zero(zero_rate - expected)


@pytest.mark.parametrize("geometry", geometries)
@pytest.mark.parametrize("protocol", ("a", "b"))
def test_mfpt_public_entry_matches_small_s_transform(geometry, protocol):
    speed, tumbling = map(sp.Rational, ("2", "7/10"))
    x0, reset = map(sp.Rational, ("1/2", "1/4"))
    wait_rate = sp.Rational(4, 5)
    ratio = sp.Rational(1, 3)
    near_ratio = ratio + sp.Rational(1, 10**10)
    # Keep sqrt(z*(z+2*gamma)) rational at both z=r and z=r+s.
    rate = 2 * tumbling * ratio**2 / (1 - ratio**2)
    small_s = 2 * tumbling * near_ratio**2 / (1 - near_ratio**2) - rate

    def wait(u):
        return wait_rate / (wait_rate + u)

    def exit_matrix(u):
        if protocol == "a":
            return renewal.protocol_a(wait, u, sp.Rational(3, 4))
        return renewal.protocol_b(wait, u, sp.Rational(1, 2))

    result = renewal.mfpt(geometry, x0, reset, speed, tumbling, rate, 1 / wait_rate, exit_matrix(0), 3)
    transform = renewal.survival_transform(geometry, x0, reset, speed, tumbling, rate,
                                           small_s, exit_matrix(small_s), 3)
    for exact, near_zero in zip(result, transform):
        exact_value, near_value = exact.evalf(40), near_zero.evalf(40)
        assert 0 < near_value <= exact_value
        assert abs((near_value - exact_value) / exact_value) < sp.Rational(1, 10**7)


@pytest.mark.parametrize("geometry", geometries)
def test_diffusive_limit_of_full_kernel(geometry):
    e = sp.Symbol("epsilon", positive=True)
    actual = rtp_free.occupation_transform(geometry, x, z, sp.sqrt(D) / e, 1 / (2 * e**2), L)
    limiting = actual.applyfunc(lambda entry: sp.limit(sp.factor(entry), e, 0, dir="+"))
    lam = sp.sqrt(z / D)
    left, right, edge = sp.exp(-lam * x), sp.exp(-lam * (L - x)), sp.exp(-lam * L)
    if geometry == "half_line":
        hit = left
    elif geometry == "absorbing":
        hit = (left + right) / (1 + edge)
    else:
        hit = (left + edge * right) / (1 + edge**2)
    assert_zero(limiting - (1 - hit) * sp.ones(2, 2) / (2 * z))
    assert_zero(D * hit.diff(x, 2) - z * hit)
    assert_zero(hit.subs(x, 0) - 1)
    if geometry == "absorbing":
        assert_zero(hit.subs(x, L) - 1)
        published = (sp.sinh(lam * x) + sp.sinh(lam * (L - x))) / sp.sinh(lam * L)
        assert_zero((hit - published).rewrite(sp.exp))
    if geometry == "reflecting":
        assert_zero(hit.diff(x).subs(x, L))


def test_brownian_renewal_and_mfpt_baselines():
    qx, qr, w = sp.symbols("q_x q_r w", positive=True)
    imbalance = sp.Symbol("w_delta", real=True)
    exit_transform = renewal.protocol_b(lambda u: w if u == s else imbalance, s, gamma_ref)
    both = sp.ones(2, 2) / 2
    h = (1 - w) / s
    limit = renewal._solve_renewal(qx * both, qr * both, r, 1 + r * h, exit_transform)
    expected = (1 + r * h) * qx * ones / (1 - r * w * qr)
    assert_zero(limit - expected)
    hit = sp.Symbol("F", positive=True)
    assert_zero(expected.subs({w: 1, qx: (1 - hit) / (s + r), qr: (1 - hit) / (s + r)})
                - (1 - hit) * ones / (s + r * hit))
    limiting_mean = renewal._solve_renewal(qx * both, qr * both, r, 1 + r * mean_wait,
                                           exit_transform.subs(w, 1))
    assert_zero(limiting_mean - (1 + r * mean_wait) * qx * ones / (1 - r * qr))


def test_ness_balance_moments_and_baselines():
    y = sp.Symbol("y", positive=True)
    atom, density = ness.stationary_position(y, r, v, gamma, mean_wait)
    variance, fourth, kurtosis = ness.stationary_moments(r, v, gamma, mean_wait)
    assert_zero(atom + 2 * sp.integrate(density, (y, 0, sp.oo)) - 1)
    assert_zero(2 * sp.integrate(y**2 * density, (y, 0, sp.oo)) - variance)
    assert_zero(2 * sp.integrate(y**4 * density, (y, 0, sp.oo)) - fourth)
    assert_zero(fourth / variance**2 - kurtosis)
    decay = sp.sqrt(r * (r + 2 * gamma)) / v
    assert_zero(v**2 * density.diff(y, 2) - r * (r + 2 * gamma) * density)
    assert_zero(-2 * v**2 * density.diff(y).subs(y, 0) - r * (r + 2 * gamma) * (1 - atom))
    assert_zero(atom.subs(mean_wait, 0))
    assert_zero(density.subs(mean_wait, 0) - decay * sp.exp(-decay * y) / 2)
    e = sp.Symbol("epsilon", positive=True)
    brownian_decay = sp.limit((decay.subs({v: sp.sqrt(D) / e, gamma: 1 / (2 * e**2)})), e, 0)
    assert_zero(brownian_decay - sp.sqrt(r / D))
    assert_zero(sp.limit(s * ness.active_mass_transform(s, r, sp.exp(-s * mean_wait)), s, 0, dir="+")
                - (1 - atom))


def test_unbounded_transient_equations_and_total_mass():
    k, offset = sp.symbols("k x_0_minus_x_r", real=True)
    w, w_delta = sp.symbols("w w_delta", positive=True)
    initial = sp.Matrix([[p0, 1 - p0]])
    wait = lambda u: w if u == s else w_delta
    for exit_matrix, internal_rate in ((renewal.protocol_a(wait, s, eta), 0),
                                       (renewal.protocol_b(wait, s, gamma_ref), gamma_ref)):
        occupancy = ness.refractory_occupation_transform(wait, s, internal_rate)
        active, refractory = ness.phase_transforms(k, s, offset, r, v, gamma, p0, exit_matrix, occupancy)
        entries = r * active.subs(k, 0)
        assert_zero(refractory - entries * occupancy)
        assert_zero(active - (sp.exp(sp.I * k * offset) * initial + entries * exit_matrix)
                    * ness.free_fourier_laplace(k, s + r, v, gamma))
        assert_zero((active.subs(k, 0) + refractory) * ones - sp.ones(1, 1) / s)
        symmetric, symmetric_ref = active.subs(p0, sp.S.Half), refractory.subs(p0, sp.S.Half)
        assert_zero(symmetric.diff(w_delta) + symmetric.diff(eta))
        assert_zero(symmetric_ref.diff(w_delta) + symmetric_ref.diff(eta))
        assert_zero(active.subs(r, 0) - sp.exp(sp.I * k * offset) * initial
                    * ness.free_fourier_laplace(k, s, v, gamma))
        assert_zero(refractory.subs(r, 0))


def test_half_line_mfpt_reduction_and_nonunique_minimum_certificate():
    u, e0, er, memory = sp.symbols("u E_0 E_r m", positive=True)
    rate = 2 * gamma * u**2 / (1 - u**2)
    scale = 2 * gamma * u / (1 - u**2)
    q = (1 - u) / (1 + u)
    assert_zero(scale**2 - rate * (rate + 2 * gamma))
    assert_zero(q - gamma / (rate + gamma + scale))
    constant = sp.Matrix([[rate + gamma, gamma], [gamma, rate + gamma]]) / (rate * (rate + 2 * gamma))
    left = sp.Matrix([q, 1])
    first = constant - e0 * left * constant[1, :]
    reset = constant - er * left * constant[1, :]
    exit_matrix = renewal.protocol_a(lambda _: sp.S.One, 0, (1 - memory) / 2)
    cminus = (1 / rate + mean_wait) * (1 + u) / er
    cplus = cminus + (1 / rate + mean_wait) * 2 * memory * u**3 / (1 - memory * u**2)
    particular = sp.Matrix([cplus, cminus])
    target = particular - cminus * er * left
    assert_zero(target - reset * ((1 + rate * mean_wait) * ones + rate * exit_matrix * target))
    at_first = particular - cminus * e0 * left
    assert_zero(at_first - first * ((1 + rate * mean_wait) * ones + rate * exit_matrix * target))
    reduced = (1 / rate + mean_wait) * (
        ((1 + u) - (1 + (1 - 2 * p0) * u) * e0) / er + 2 * p0 * memory * u**3 / (1 - memory * u**2)
    )
    assert_zero(renewal.average_initial_direction(at_first, p0) - reduced)

    # Rational bounds for the separator and competing rates in the derivation.
    low, separator, high = map(sp.Rational, ("1/10", "1/2", "19/20"))
    xreset = sp.Rational(1, 10000)

    def rate_at(spin_ratio):
        return 2 * spin_ratio**2 / (1 - spin_ratio**2)

    def scale_at(spin_ratio):
        return rate_at(spin_ratio) / spin_ratio

    assert scale_at(separator) * (1 - xreset) > 1
    assert scale_at(high) * xreset < sp.Rational(1, 500)
    assert (1 + high) * 500 / 499 - 2 * high**3 / (1 + high**2) < sp.Rational(11, 10)
    assert scale_at(low) * xreset < sp.Rational(1, 1000)
    assert (2 * low + (1 - low) * scale_at(low)) * 1000 / 999 < sp.Rational(2, 5)
    assert sp.Rational(11, 10) / rate_at(high) < sp.Rational(6, 5)
    assert (50 + 1 / rate_at(low)) * sp.Rational(2, 5) < 40
