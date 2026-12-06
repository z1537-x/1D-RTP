"""Regression checks for event timing and independent-path uncertainty."""

import unittest

import numpy as np

from .event_driven_rtp import RTP, sample_first_passage, sample_paired_rates, sample_stationary_rewards
from .validate_analytics import METRIC_NAMES, Moments, stationary_metrics


class EventDrivenTests(unittest.TestCase):
    def test_exact_ballistic_absorption_and_reflection(self):
        for model, expected in (
            (RTP("half_line", x0=0.3, v=2., gamma=0., r=0., p0=0.), 0.15),
            (RTP("absorbing", x0=0.3, v=2., gamma=0., r=0., p0=1.), 0.35),
            (RTP("reflecting", x0=0.3, v=2., gamma=0., r=0., p0=1.), 0.85),
        ):
            times, absorbed = sample_first_passage(model, 16, 81)
            np.testing.assert_allclose(times, expected, atol=1e-15)
            self.assertTrue(absorbed.all())

    def test_reset_clock_paused_and_censoring_in_refractory_phase(self):
        model = RTP("absorbing", x0=0.5, xr=0.5, gamma=0., r=1000., wait=2.)
        times, absorbed = sample_first_passage(model, 64, 764, horizon=0.25)
        np.testing.assert_array_equal(times, 0.25)
        self.assertFalse(absorbed.any())

    def test_frozen_protocol_b_matches_preservation_on_same_stream(self):
        first = RTP("reflecting", x0=0.23, xr=0.72, gamma=1.2, r=0.8, wait=0.25, law="erlang2")
        second = RTP("reflecting", x0=0.23, xr=0.72, gamma=1.2, r=0.8, wait=0.25, law="erlang2", protocol="B")
        np.testing.assert_array_equal(sample_first_passage(first, 256, 122)[0],
                                      sample_first_passage(second, 256, 122)[0])

    def test_paired_samples_are_identical_if_no_reset_precedes_absorption(self):
        model = RTP("absorbing", x0=0.4, gamma=0., r=0.6, p0=0., eta=1., wait=0.8)
        paired = sample_paired_rates(model, 1000, 963)
        np.testing.assert_allclose(paired[:, 0], 0.4, atol=1e-15)
        self.assertGreater(np.count_nonzero(paired[:, 1] == paired[:, 0]), 0)
        self.assertGreater(np.count_nonzero(paired[:, 1] > paired[:, 0]), 0)

    def test_stationary_exact_piecewise_rewards(self):
        model = RTP("whole_line", gamma=0., r=0.9, v=1.5, wait=0.25, eta=1.)
        samples = sample_stationary_rewards(model, 200, 1, [-np.inf, -1.0, 0.0, 1.0, np.inf], 554)
        active = samples[:, 0] - samples[:, 1]
        np.testing.assert_allclose(samples[:, 1], 0.25)
        np.testing.assert_allclose(samples[:, 2:-2].sum(axis=1), active)
        np.testing.assert_allclose(samples[:, -2], model.v**2 * active**3 / 3.)
        np.testing.assert_allclose(samples[:, -1], model.v**4 * active**5 / 5.)

    def test_merged_covariance_and_stationary_ratio_se(self):
        data = np.random.default_rng(19).uniform(0.1, 0.9, (60, len(METRIC_NAMES) + 1))
        data[:, 0] += 2.
        moments = Moments()
        moments.add(data[:17])
        moments.add(data[17:])
        results, _ = stationary_metrics(moments, np.ones(len(METRIC_NAMES)))
        np.testing.assert_allclose(moments.mean, data.mean(axis=0))
        expected = data[:, 1:].sum(axis=0) / data[:, 0].sum()
        expected_se = np.std(data[:, 1:] - data[:, :1] * expected, axis=0, ddof=1) / (
            np.sqrt(len(data)) * data[:, 0].mean())
        np.testing.assert_allclose([row['estimate'] for row in results.values()], expected)
        np.testing.assert_allclose([row['se'] for row in results.values()], expected_se)
