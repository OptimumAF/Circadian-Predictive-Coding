"""Inert staging and sequence checks. No framework or learner calls."""

from importlib import import_module
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from src.core.demonstration_episode import DemonstrationTransition
from src.core.legal_policy_gradient import LegalPolicyGradientEpisode
from src.core.policy_gradient_episode import PolicyGradientEpisode, policy_gradient_weights

adapter = import_module("src.adapters.torch_recurrent_truncated_reward")
RAW = ((0.25, 0.75),) * 5
CONDITIONED = ((1.0, 0.0),) * 5
WEIGHTS = (0.0625,) * 5


def packet(*, legal=False, role="train"):
    points = ((0.0,), (0.25,), (0.5,), (0.75,), (1.0,), (0.0,))
    episode = PolicyGradientEpisode(
        "scripted",
        "test",
        role,
        tuple(
            DemonstrationTransition(i, points[i], 0, float(i == 4), points[i + 1], i == 4, 2)
            for i in range(5)
        ),
        CONDITIONED if legal else RAW,
        "terminal",
        2,
    )
    if legal:
        return LegalPolicyGradientEpisode(episode, ((0,),) * 5, RAW)
    return episode


class LearnerPort:
    def __init__(self):
        self.policy = SimpleNamespace(
            feature_dim=1, hidden_dim=1, num_classes=2, max_episode_steps=5
        )
        self.saved = SimpleNamespace(completed_updates=3, training_examples=12, policy=self.policy)
        self.live = object()
        self.order = []

    def snapshot_state(self):
        return self.saved

    @property
    def _payload(self):
        return self.live

    @_payload.setter
    def _payload(self, value):
        self.order.append("publish")
        self.live = value


class Carry:
    """Detaching changes token identity while preserving its position."""

    def __init__(self, end, events):
        self.end = end
        self.events = events
        self.detached = False

    def detach(self):
        self.events.append(("detach", self.end))
        token = Carry(self.end, self.events)
        token.detached = True
        return token


class TruncatedRewardTest(unittest.TestCase):
    def setUp(self):
        self.learner = LearnerPort()
        self.old = self.learner.live
        self.order = self.learner.order
        self.events: list[tuple[str, object]] = []
        self.params = object()
        self.opt = Mock()
        self.loss = Mock()
        self.loss.item.return_value = 0.375
        self.opt.zero_grad.side_effect = lambda **_: self.order.append("zero")
        self.loss.backward.side_effect = lambda: self.order.append("backward")
        self.opt.step.side_effect = lambda: self.order.append("step")
        self.capture = Mock(side_effect=lambda *_: self.order.append("capture"))
        self.restored = Mock(return_value=(self.params, self.opt))
        self.same = Mock(return_value=True)
        self.whole = Mock(return_value=self.loss)
        self.window_loss = Mock(return_value=self.loss)
        self.weights = Mock(wraps=policy_gradient_weights)
        self.native = Mock()
        self.native.zeros.side_effect = lambda *_, **kw: Carry(0, self.events)
        self.native.cat.side_effect = lambda chunks, dim: tuple(i for part in chunks for i in part)
        self.raw = Mock(return_value=RAW)
        self.features = tuple(range(5))
        self.forward = Mock(side_effect=self.forward_rows)
        arrays = SimpleNamespace(
            float64="float64",
            array=lambda data, **kw: tuple(data),
            allclose=lambda left, right, **kw: tuple(left) == tuple(right),
        )
        ports = patch.multiple(
            adapter,
            TorchRecurrentLearner=LearnerPort,
            _snapshot=lambda value: value,
            _same_snapshot=self.same,
            _features=lambda *_: self.features,
            _restore=self.restored,
            _capture=self.capture,
            _reward_loss=self.whole,
            policy_gradient_weights=self.weights,
            require_torch=lambda: self.native,
            _forward=self.forward,
            _probabilities=self.raw,
            np=arrays,
        )
        ports.start()
        self.addCleanup(ports.stop)

    def forward_rows(self, parameters, rows, hidden, **kwargs):
        self.assertIs(parameters, self.params)
        self.assertEqual(hidden.end, rows[0])
        self.assertEqual(hidden.detached, rows[0] != 0)
        self.events.append(("forward", rows))
        return rows, Carry(rows[-1] + 1, self.events)

    def stage(self, span=2, *, legal=False, role="train"):
        with patch.object(adapter, "_loss_from_logits", self.window_loss):
            return adapter.train_truncated_reward_episode(
                self.learner,
                packet(legal=legal, role=role),
                self.learner.saved,
                unroll=span,
                discount=0.5,
            )

    def test_tail_carry_weights_and_single_publication(self):
        result = self.stage()
        self.assertEqual(result.definition, adapter.TORCH_RECURRENT_TRUNCATED_REWARD_ID)
        self.assertEqual(result.value, 0.375)
        self.assertEqual(
            self.events,
            [
                ("forward", (0, 1)),
                ("detach", 2),
                ("forward", (2, 3)),
                ("detach", 4),
                ("forward", (4,)),
            ],
        )
        self.native.zeros.assert_called_once_with((1, 1), dtype=self.native.float32, device="cpu")
        self.native.cat.assert_called_once()
        self.weights.assert_called_once_with(packet(), 0.5)
        self.whole.assert_not_called()
        self.window_loss.assert_called_once_with(self.features, packet(), WEIGHTS, legal=None)
        self.assertEqual(self.order, ["zero", "backward", "step", "capture", "publish"])
        self.opt.zero_grad.assert_called_once_with(set_to_none=True)
        self.capture.assert_called_once_with(self.params, self.opt, self.learner.policy, 4, 17)
        self.assertEqual(self.learner.live, (self.params, self.opt, 4, 17))

    def test_unit_span_cuts_every_boundary_without_final_detach(self):
        result = self.stage(1, legal=True)
        self.assertEqual(result.definition, adapter.TORCH_RECURRENT_LEGAL_TRUNCATED_REWARD_ID)
        self.assertEqual([i for kind, i in self.events if kind == "detach"], [1, 2, 3, 4])
        self.assertEqual(self.forward.call_count, 5)
        self.weights.assert_called_once_with(packet(legal=True).episode, 0.5)
        self.assertEqual(self.window_loss.call_args.kwargs["legal"], packet(legal=True))

    def test_exact_span_uses_original_loss(self):
        self.stage(5)
        self.whole.assert_called_once_with(self.params, self.features, packet(), WEIGHTS, 1)
        self.forward.assert_not_called()
        self.window_loss.assert_not_called()
        self.assertEqual(self.order, ["zero", "backward", "step", "capture", "publish"])

    def test_larger_span_retains_legal_support(self):
        self.stage(16, legal=True)
        self.whole.assert_called_once()
        self.assertEqual(self.whole.call_args.kwargs["legal"], packet(legal=True))
        self.window_loss.assert_not_called()

    def test_invalid_spans_and_roles_do_not_stage(self):
        for span in (0, True, 2.0, 17):
            with self.subTest(span=span), self.assertRaises(ValueError):
                self.stage(span)
        for role in ("probe_train", "final_test"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                self.stage(role=role)
        self.restored.assert_not_called()
        self.assertIs(self.learner.live, self.old)

    def test_wrong_geometry_counter_overflow_and_stale_behavior(self):
        self.learner.policy.feature_dim = 2
        with self.assertRaises(ValueError):
            self.stage()
        self.learner.policy.feature_dim = 1
        self.learner.saved.training_examples = 2**53 - 1
        with self.assertRaises(ValueError):
            self.stage()
        self.learner.saved.training_examples = 12
        self.same.return_value = False
        with self.assertRaises(ValueError):
            self.stage()
        self.restored.assert_not_called()
        self.assertIs(self.learner.live, self.old)

    def test_capture_failure_leaves_paid_step_unpublished(self):
        self.capture.side_effect = RuntimeError("capture")
        with self.assertRaisesRegex(RuntimeError, "capture"):
            self.stage()
        self.assertEqual(self.order, ["zero", "backward", "step"])
        self.capture.assert_called_once()
        self.assertIs(self.learner.live, self.old)

    def test_failed_backward_cannot_step(self):
        self.loss.backward.side_effect = RuntimeError("backward")
        with self.assertRaisesRegex(RuntimeError, "backward"):
            self.stage()
        self.loss.backward.assert_called_once()
        self.opt.step.assert_not_called()
        self.capture.assert_not_called()
        self.assertIs(self.learner.live, self.old)

    def test_failed_second_forward_does_not_score_or_publish(self):
        self.forward.side_effect = [((0, 1), Carry(2, self.events)), RuntimeError("middle")]
        with self.assertRaisesRegex(RuntimeError, "middle"):
            self.stage()
        self.assertEqual(self.forward.call_count, 2)
        self.assertEqual(self.events, [("detach", 2)])
        self.window_loss.assert_not_called()
        self.assertEqual(self.order, [])
        self.assertIs(self.learner.live, self.old)

    def test_wrong_raw_law_refused_before_mask_or_score(self):
        self.raw.return_value = ((0.5, 0.5),) * 5
        for legal in (None, packet(legal=True)):
            with self.assertRaisesRegex(ValueError, "recorded behavior"):
                adapter._loss_from_logits(
                    object(), packet() if legal is None else legal.episode, WEIGHTS, legal=legal
                )
        self.native.zeros_like.assert_not_called()
        self.native.log_softmax.assert_not_called()

    def law(self, conditional):
        self.native.zeros_like.return_value = MagicMock()
        self.native.isfinite.return_value.all.return_value.item.return_value = True
        self.native.softmax.return_value.detach.return_value.cpu.return_value.numpy.return_value = (
            conditional
        )

    def test_mismatched_masked_law_refused_even_when_raw_matches(self):
        self.law(RAW)
        legal = packet(legal=True)
        with self.assertRaisesRegex(ValueError, "masked native"):
            adapter._loss_from_logits(Mock(), legal.episode, WEIGHTS, legal=legal)
        self.native.softmax.assert_called_once()
        self.native.log_softmax.assert_not_called()

    def test_zero_selected_support_refused_before_mask(self):
        legal = packet(legal=True)
        with patch.object(adapter, "condition_action_probabilities", return_value=(0.0, 1.0)):
            with self.assertRaisesRegex(ValueError, "conditional behavior"):
                adapter._loss_from_logits(Mock(), legal.episode, WEIGHTS, legal=legal)
        self.native.zeros_like.assert_not_called()
        self.native.log_softmax.assert_not_called()

    def test_conditioned_sum_uses_mask_and_original_weights(self):
        self.law(CONDITIONED)
        legal = packet(legal=True)
        logits = Mock()
        actions, coefficients = object(), MagicMock()
        self.native.tensor.side_effect = [actions, coefficients]
        log_scores = MagicMock()
        self.native.log_softmax.return_value = log_scores
        loss = adapter._loss_from_logits(logits, legal.episode, WEIGHTS, legal=legal)
        mask = self.native.zeros_like.return_value
        self.assertEqual(mask.__setitem__.call_args_list, [call((i, [0]), True) for i in range(5)])
        logits.masked_fill.assert_called_once_with(mask.__invert__.return_value, float("-inf"))
        self.native.log_softmax.assert_called_once_with(logits.masked_fill.return_value, dim=1)
        self.assertEqual(
            self.native.tensor.call_args_list,
            [
                call([0] * 5, dtype=self.native.int64),
                call(WEIGHTS, dtype=self.native.float32, device="cpu"),
            ],
        )
        self.native.arange.assert_called_once_with(5)
        log_scores.__getitem__.assert_called_once_with((self.native.arange.return_value, actions))
        coefficients.__mul__.assert_called_once_with(log_scores.__getitem__.return_value)
        product = coefficients.__mul__.return_value
        product.sum.assert_called_once_with()
        self.assertIs(loss, product.sum.return_value.__neg__.return_value)
