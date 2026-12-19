"""Small, data-free regression tests for the shared AWP hook and its budget."""
import copy
import math
import unittest
from collections import OrderedDict

import torch
from torch import nn

from src.awp import AdaptiveAWP, AdvWeightPerturb
from src.utils import STAGE_NAMES


def make_awp(**kwargs):
    # Two weight tensors per stage, plus ineligible biases, stem and head.
    model = nn.Sequential(OrderedDict([
        ("stem", nn.Linear(2, 2)),
        *((s, nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))) for s in STAGE_NAMES),
        ("head", nn.Linear(2, 2)),
    ]))
    proxy = copy.deepcopy(model)
    return AdaptiveAWP(model, proxy, torch.optim.SGD(proxy.parameters(), lr=0.1), **kwargs)


@torch.no_grad()
def set_scores(awp, scores):
    # ||W|| = sqrt(3^2 + 4^2) = 5. A missing gradient contributes 0 to ||g||.
    for stage, score in zip(STAGE_NAMES, scores):
        first, second = getattr(awp.proxy, stage)
        first.weight.fill_(1.5)
        second.weight.fill_(2.0)
        first.weight.grad = torch.full_like(first.weight, 2.5 * score)
        second.weight.grad = None
        first.bias.grad = torch.full_like(first.bias, 1e6)
    awp.proxy.stem.weight.grad = torch.full_like(awp.proxy.stem.weight, 1e6)


class AdaptiveAWPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def check_budget(self, awp, coeffs):
        self.assertEqual(tuple(coeffs), STAGE_NAMES)
        self.assertTrue(all(math.isfinite(c) and c >= 0 for c in coeffs.values()))
        self.assertTrue(math.isclose(sum(c*c for c in coeffs.values()), 2 * awp.gamma**2,
                                     rel_tol=1e-12, abs_tol=1e-20))

    def test_joint_norm_and_proportional_allocation(self):
        awp = make_awp(gamma=0.03)
        set_scores(awp, (1, 2, 3, 4))
        # Exclude one-dimensional weights and matrices not named "weight".
        awp.proxy.layer1.scale_weight = nn.Parameter(torch.full((2,), 999.0))
        awp.proxy.layer2.offset = nn.Parameter(torch.full((2, 2), 999.0))
        coeffs = awp._compute_stage_gammas_after_backward(0)
        self.check_budget(awp, coeffs)
        for index, stage in enumerate(STAGE_NAMES, 1):
            self.assertAlmostEqual(awp.ema_scores[stage], index, places=10)
            self.assertAlmostEqual(coeffs[stage], awp.gamma * index / math.sqrt(15), places=12)

    def test_start_epoch_initializes_ema_only_on_first_adaptive_step(self):
        awp = make_awp(start_epoch=100)
        set_scores(awp, (4, 3, 2, 1))
        warm = awp._compute_stage_gammas_after_backward(99)
        self.assertEqual(awp.ema_scores, {})
        self.assertEqual(warm, {stage: awp.gamma / math.sqrt(2) for stage in STAGE_NAMES})
        set_scores(awp, (1, 2, 3, 4))
        active = awp._compute_stage_gammas_after_backward(100)
        self.assertAlmostEqual(active["layer4"] / active["layer1"], 4.0)
        self.check_budget(awp, active)

    def test_ema_is_updated_each_batch_before_normalization(self):
        awp = make_awp(ema_beta=0.75)
        set_scores(awp, (1, 2, 3, 4))
        awp._compute_stage_gammas_after_backward(0)
        set_scores(awp, (8, 6, 4, 2))
        coeffs = awp._compute_stage_gammas_after_backward(0)
        for stage, expected in zip(STAGE_NAMES, (2.75, 3.0, 3.25, 3.5)):
            self.assertAlmostEqual(awp.ema_scores[stage], expected)
        self.assertAlmostEqual(coeffs["layer4"] / coeffs["layer1"], 3.5/2.75)
        self.check_budget(awp, coeffs)

    def test_ema_off_uses_instantaneous_scores(self):
        awp = make_awp(disable_ema=True)
        set_scores(awp, (1, 2, 3, 4))
        first = awp._compute_stage_gammas_after_backward(0)
        set_scores(awp, (40, 30, 20, 10))
        last = awp._compute_stage_gammas_after_backward(1)
        self.assertEqual(awp.ema_scores, {})
        for a, b in zip(first.values(), reversed(last.values())):
            self.assertAlmostEqual(a, b, places=12)
        self.check_budget(awp, last)

    def test_zero_and_extreme_sensitivities(self):
        awp = make_awp(disable_ema=True)
        zero = awp._compute_stage_gammas_after_backward(0)
        self.assertEqual(zero, awp.get_stage_gammas())
        set_scores(awp, (0, 0, 0, 1))
        with torch.no_grad():
            for param in awp.proxy.layer4.parameters():
                param.zero_()
        extreme = awp._compute_stage_gammas_after_backward(0)
        self.assertGreater(min(extreme.values()), 0)
        self.assertAlmostEqual(extreme["layer4"] / extreme["layer1"], 9.0)
        self.check_budget(awp, extreme)

    def test_nonfinite_batch_does_not_poison_ema(self):
        awp = make_awp()
        set_scores(awp, (1, 2, 3, 4))
        awp._compute_stage_gammas_after_backward(0)
        previous = dict(awp.ema_scores)
        for bad in (math.nan, math.inf):
            set_scores(awp, (bad, 1, 1, 1))
            self.assertEqual(awp._compute_stage_gammas_after_backward(1), awp._init_stage_gammas())
            self.assertEqual(awp.ema_scores, previous)

    def test_real_backward_perturb_and_restore(self):
        awp = make_awp()
        original = copy.deepcopy(awp.model.state_dict())
        diff = awp.calc_awp(torch.randn(5, 2), torch.tensor([0, 1, 0, 0, 1]))
        gammas = awp.get_stage_gammas()
        self.check_budget(awp, gammas)
        self.assertEqual(len(diff), 8)
        for stage in STAGE_NAMES:
            weights = [m.weight for m in getattr(awp.model, stage)]
            grads = [m.weight.grad for m in getattr(awp.proxy, stage)]
            # The model still holds the pre-step weights. The proxy has already stepped.
            expected = torch.stack(grads).norm() / torch.stack(weights).norm()
            self.assertAlmostEqual(awp.ema_scores[stage], expected.item(), places=6)
            for i in (0, 1):
                key = f"{stage}.{i}.weight"
                self.assertAlmostEqual((diff[key].norm() / original[key].norm()).item(),
                                       gammas[stage], places=7)
        awp.perturb(diff)
        self.assertFalse(torch.equal(awp.model.layer1[0].weight, original["layer1.0.weight"]))
        awp.restore(diff)
        for key, value in awp.model.state_dict().items():
            torch.testing.assert_close(value, original[key], rtol=1e-6, atol=1e-7)

    def test_zero_budget_and_invalid_parameters(self):
        awp = make_awp(gamma=0)
        set_scores(awp, (1, 2, 3, 4))
        self.check_budget(awp, awp._compute_stage_gammas_after_backward(0))
        for invalid in (dict(gamma=-0.1), dict(gamma=math.nan), dict(start_epoch=-1),
                        dict(ema_beta=-0.1), dict(ema_beta=1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                make_awp(**invalid)

    def test_equal_budget_matches_two_reference_modes(self):
        awp = make_awp()
        set_scores(awp, (1, 3, 2, 4))
        self.check_budget(awp, awp._compute_stage_gammas_after_backward(0))
        for mode in ("uniform", "rat_wp"):
            baseline = AdvWeightPerturb(awp.model, awp.proxy, awp.proxy_optim, mode=mode)
            self.check_budget(awp, baseline.get_stage_gammas())


if __name__ == "__main__":
    unittest.main()
