"""Independent mathematical checks for the offline Wan reference.

Synthetic float64 arrays; no checkpoint, GPU, or native BF16 claim. The
common-basis tests explicitly assume V_fit == V_emit; the separate-basis test
checks the more general fixed-gain line by recomputing its linked coefficients.
"""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from tools.wan_functional_recovery import reference as ref


@unittest.skipIf(np is None, "Wan reference mathematics requires NumPy")
class WanFunctionalRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261216)
        self.n, self.p, self.d, self.r = 19, 5, 12, 3
        self.qp = self.rng.normal(size=(self.p, self.r))
        self.target = self.rng.normal(size=(self.p, self.d))
        self.v = self.rng.normal(size=(self.r, self.d))
        factor = self.rng.normal(size=(self.p, self.p))
        self.h = factor @ factor.T + np.eye(self.p)
        self.g0 = self.rng.normal(size=self.r)

    def test_shared_gate_matches_hadamard_and_raw_profile(self):
        gate = self.rng.normal(size=self.d)
        pi = np.eye(self.d) - np.ones((self.d, self.d)) / self.d
        weighted_metric = np.diag(gate) @ pi @ np.diag(gate)
        iq = np.linalg.solve(self.h, self.qp)
        for metric, output_metric, kwargs in (
            ("raw", np.eye(self.d), {}),
            ("gate_center", weighted_metric, {"gate": gate}),
        ):
            with self.subTest(metric=metric):
                gram = (self.qp.T @ iq) * (self.v @ output_metric @ self.v.T)
                rhs = (iq * (self.target @ output_metric @ self.v.T)).sum(axis=0)
                expected = np.linalg.solve(gram, rhs)
                fit = ref.fit_profile_gain(
                    self.qp, self.target, self.v, self.h, self.g0,
                    metric=metric, **kwargs
                )
                np.testing.assert_allclose(fit.gain, expected, rtol=1e-11, atol=1e-12)
                self.assertLessEqual(fit.loss_after, fit.loss_before + 1e-12)
        broadcast = ref.fit_profile_gain(
            self.qp, self.target, self.v, self.h, self.g0,
            metric="gate_center", gate=np.broadcast_to(gate, (self.p, self.d))
        )
        np.testing.assert_allclose(broadcast.gain, fit.gain, rtol=1e-12, atol=1e-12)

    def test_row_gate_precedes_correlated_row_whitening(self):
        gate = self.rng.normal(size=(self.p, self.d))
        # Independent indexed contraction: H^{-1}_{pq} pairs transformed
        # physical rows p,q; no Cholesky-design construction is reused.
        phi = self.qp[:, :, None] * self.v[None, :, :] * gate[:, None, :]
        phi -= phi.mean(axis=-1, keepdims=True)
        truth = self.target * gate
        truth -= truth.mean(axis=-1, keepdims=True)
        hi = np.linalg.inv(self.h)
        gram = np.einsum("pq,pad,qbd->ab", hi, phi, phi)
        rhs = np.einsum("pq,pad,qd->a", hi, phi, truth)
        fit = ref.fit_profile_gain(
            self.qp, self.target, self.v, self.h, self.g0,
            metric="gate_center", gate=gate
        )
        np.testing.assert_allclose(
            fit.gain, np.linalg.solve(gram, rhs), rtol=1e-11, atol=1e-12
        )
        # A plausible incorrect order produces a different optimum.
        chol = np.linalg.cholesky(self.h)

        def whiten_then_gate(rows):
            weighted = np.linalg.solve(chol, rows) * gate
            return (weighted - weighted.mean(axis=1, keepdims=True)).ravel()

        other_design = np.column_stack([
            whiten_then_gate(self.qp[:, a, None] * self.v[a])
            for a in range(self.r)
        ])
        other = np.linalg.lstsq(
            other_design, whiten_then_gate(self.target), rcond=None
        )[0]
        self.assertGreater(np.linalg.norm(other - fit.gain), 1e-3)
        residual = truth - np.einsum("a,pad->pd", other, phi)
        other_loss = float(np.einsum("pq,pd,qd->", hi, residual, residual))
        self.assertGreater(other_loss, fit.loss_after + 1e-5)

        # Center-before-gate incorrectly erases a physically visible error.
        np.testing.assert_allclose(
            ref.gate_center(np.ones((1, 2)), np.array([1., 2.])),
            np.array([[-.5, .5]])
        )

    def test_singular_measurements_retain_previous_gain_nullspace(self):
        q, v = self.qp.copy(), self.v.copy()
        q[:, 2], v[2] = q[:, 1], v[1]
        gate = self.rng.normal(size=(self.p, self.d))
        fit = ref.fit_profile_gain(
            q, self.target, v, self.h, self.g0, metric="gate_center", gate=gate
        )
        # The last two measurement columns coincide, so their difference
        # is unobservable and must retain the original gain component.
        null = np.array([0., 1., -1.]) / np.sqrt(2)
        self.assertEqual(fit.numerical_rank, 2)
        self.assertAlmostEqual(float(null @ fit.gain), float(null @ self.g0), places=12)
        all_zero = ref.fit_profile_gain(
            self.qp, self.target, self.v, self.h, self.g0,
            metric="gate_center", gate=np.zeros(self.d)
        )
        self.assertEqual(all_zero.numerical_rank, 0)
        np.testing.assert_array_equal(all_zero.gain, self.g0)

    def _family_data(self):
        base = self.rng.normal(size=(self.n, self.d))
        q = self.rng.normal(size=(self.n, self.r))
        x = self.rng.normal(size=(self.n, 7))
        probes = np.array([0, 2, 4, 6, 8])
        k = x @ x[probes].T / 7
        h = k[probes] + self.h
        observed = base[probes] + self.target
        return base, q, k, h, probes, observed

    def test_linked_kernel_family_and_three_probe_error_stages(self):
        base, q, k, h, probes, observed = self._family_data()
        qp = q[probes]
        g1 = self.rng.normal(size=self.r)
        eta = .5
        family = ref.build_gain_family(
            base, q, k, qp, self.target, self.v, h,
            eta=eta, protected_rows=probes, observed=observed
        )
        coeff0 = np.linalg.solve(h, self.target - (qp * self.g0) @ self.v)
        profile = self.target - (qp * g1) @ self.v
        coeff1 = np.linalg.solve(h, profile)
        before = base + (q * g1) @ self.v + eta * k @ coeff1
        pre_error = observed - before[probes]
        expected_pre = (np.eye(self.p) - eta * k[probes] @ np.linalg.inv(h)) @ profile
        np.testing.assert_allclose(pre_error, expected_pre, rtol=1e-11, atol=1e-12)
        self.assertGreater(np.linalg.norm(profile - pre_error), 1e-4)
        np.testing.assert_allclose(
            ref.kernel_coefficients(qp, self.target, self.v, h, g1),
            coeff1, rtol=1e-12, atol=1e-12
        )
        direct = before.copy()
        direct[probes] = observed
        np.testing.assert_allclose(family.evaluate(g1), direct, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(family.evaluate(g1)[probes], observed)
        np.testing.assert_array_equal(
            family.delta(g1 - self.g0)[probes], np.zeros((self.p, self.d))
        )
        fixed_coeff_candidate = base + (q * g1) @ self.v + eta * k @ coeff0
        nonprobes = np.setdiff1d(np.arange(self.n), probes)
        self.assertGreater(
            np.linalg.norm(fixed_coeff_candidate[nonprobes] - direct[nonprobes]), 1e-3
        )

    def test_gain_line_supports_distinct_fitting_and_emitting_bases(self):
        base, q, k, h, probes, _ = self._family_data()
        qp = q[probes]
        fit_basis = self.v
        emit_basis = self.v + .2 * self.rng.normal(size=self.v.shape)
        g1 = self.rng.normal(size=self.r)

        def native_real_family(gain, emit):
            coeff = np.linalg.solve(h, self.target - (qp * gain) @ fit_basis)
            return base + (q * gain) @ emit + .5 * k @ coeff

        expected = native_real_family(g1, emit_basis) - native_real_family(self.g0, emit_basis)
        delta = ref.gain_line_delta(
            q, k, qp, h, g1 - self.g0, fit_basis, basis_emit=emit_basis, eta=.5
        )
        np.testing.assert_allclose(delta, expected, rtol=1e-11, atol=1e-12)
        common = ref.gain_line_delta(q, k, qp, h, g1 - self.g0, fit_basis)
        common_expected = native_real_family(g1, fit_basis) - native_real_family(self.g0, fit_basis)
        np.testing.assert_allclose(common, common_expected, rtol=1e-11, atol=1e-12)
        self.assertGreater(np.linalg.norm(common - expected), 1e-3)

    def _head_data(self, observers=6):
        state = self.rng.normal(size=(observers, self.d))
        direction = self.rng.normal(size=state.shape) * 2
        scale = self.rng.normal(size=state.shape)
        shift = self.rng.normal(size=state.shape)
        weight = self.rng.normal(size=(4, self.d))
        bias = self.rng.normal(size=4)

        def direct(alpha, use_direction=direction):
            z = state + alpha * use_direction
            z = z - z.mean(axis=1, keepdims=True)
            z /= np.sqrt(np.mean(z*z, axis=1, keepdims=True) + 1e-6)
            return (z * scale + shift) @ weight.T + bias

        return state, direction, scale, shift, weight, bias, direct

    def test_terminal_two_by_two_gram_keeps_finite_layernorm(self):
        state, direction, scale, shift, weight, bias, direct = self._head_data()
        truth = direct(.5)
        gram = ref.terminal_line_gram(
            state, direction, scale, shift, weight, bias, truth, 1e-6
        )
        expected = np.stack([
            np.sum((direct(alpha) - truth)**2, axis=1)
            for alpha in ref.TERMINAL_ALPHAS
        ])
        np.testing.assert_allclose(
            gram.loss(ref.TERMINAL_ALPHAS), expected, rtol=1e-11, atol=1e-10
        )
        np.testing.assert_allclose(gram.loss(.5), expected[2], rtol=1e-11, atol=1e-10)
        self.assertEqual(gram.norm.shape[1:], (2, 2))
        centered = state - state.mean(axis=1, keepdims=True)
        centered_direction = direction - direction.mean(axis=1, keepdims=True)
        # Freezing the LN denominator is a different function for finite alpha.
        frozen = (
            (centered + centered_direction)
            / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-6)
            * scale + shift
        ) @ weight.T + bias
        frozen_loss = np.sum((frozen - truth)**2, axis=1)
        self.assertGreater(np.linalg.norm(frozen_loss - expected[-1]), 1e-2)

    def test_terminal_selection_uses_train_only_and_smallest_exact_tie(self):
        state, direction, scale, shift, weight, bias, direct = self._head_data()
        train_rows, held_rows = slice(0, 3), slice(3, None)
        training = ref.terminal_line_gram(
            state[train_rows], direction[train_rows], scale[train_rows],
            shift[train_rows], weight, bias, direct(.25)[train_rows], 1e-6
        )
        heldout = ref.terminal_line_gram(
            state[held_rows], direction[held_rows], scale[held_rows],
            shift[held_rows], weight, bias, direct(1.)[held_rows], 1e-6
        )
        choice = ref.select_terminal_alpha(training)
        self.assertEqual(choice.alpha, .25)
        # The heldout target explicitly prefers another alpha; it is evaluated
        # only after selection, not supplied to the selector.
        self.assertEqual(
            ref.TERMINAL_ALPHAS[int(np.argmin(heldout.loss(ref.TERMINAL_ALPHAS).mean(axis=1)))],
            1.
        )
        report = heldout.loss(choice.alpha)
        self.assertEqual(report.shape, (len(state[held_rows]),))
        self.assertGreater(float(np.mean(report)), 1e-4)
        self.assertEqual(ref.select_terminal_alpha(training).alpha, .25)
        ties = ref.terminal_line_gram(
            state, np.zeros_like(direction), scale, shift, weight, bias, direct(.25), 1e-6
        )
        tie = ref.select_terminal_alpha(ties)
        self.assertEqual(tie.alpha, 0.)
        np.testing.assert_array_equal(
            tie.train_mean_losses, np.full(len(ref.TERMINAL_ALPHAS), tie.train_mean_losses[0])
        )

    def test_history_map_and_two_difference_streams_match_finite_substitution(self):
        du = self.rng.normal(size=(self.n, self.d))
        epsilon = self.rng.normal(scale=.03, size=du.shape)
        a0 = self.rng.normal(size=(self.d, self.d))
        jmap = self.rng.normal(size=(self.d, self.r))
        selected = self.rng.normal(size=(self.n, self.r))
        base = self.rng.normal(size=du.shape)
        probes = np.array([0, 2, 4, 6, 8])
        observed = self.rng.normal(size=(len(probes), self.d))

        def finite(du32, dub):
            y = base + dub @ a0 + ((selected - du32 @ jmap) * self.g0) @ self.v
            y[probes] = observed
            return y

        expected = finite(du - epsilon, du - epsilon) - finite(du, du)
        predicted = ref.history_delta(
            epsilon, a0, jmap, self.g0, self.v, protected_rows=probes
        )
        np.testing.assert_allclose(predicted, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_array_equal(predicted[probes], np.zeros_like(observed))
        delta_du32 = -epsilon
        delta_dub = delta_du32 + self.rng.normal(scale=.003, size=du.shape)
        expected_split = finite(du + delta_du32, du + delta_dub) - finite(du, du)
        split = ref.history_delta_from_operands(
            delta_du32, delta_dub, a0, jmap, self.g0, self.v,
            protected_rows=probes
        )
        np.testing.assert_allclose(split, expected_split, rtol=1e-11, atol=1e-12)
        self.assertGreater(np.linalg.norm(predicted - expected_split), 1e-3)


if __name__ == "__main__":
    unittest.main()
