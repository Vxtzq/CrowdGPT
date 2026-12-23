"""A retry must leave exactly one gradient contribution per microbatch."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest(f"needs torch: {exc}")

import client


class _TinyModel(torch.nn.Module):
    _is_crowd_v17 = True
    effective_layers = 28
    ckpt_blocks = 0
    use_ckpt = use_loss_ckpt = False
    main_device = accel_device = torch.device("cpu")

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.table = torch.nn.Embedding(10, 1, sparse=True)


def _forward(model, x, y, sl, ua, ad, scale, preview, loss_chunk):
    model.last_next_token_ce = x.float().mean()
    loss = model.weight * x.float().mean() + model.table(y).mean()
    return loss * scale, [x.item()] if preview else []


def _step(model, value, window, ladder):
    x = torch.tensor([[value]])
    return client.trainstep._train_step(model, x, x, 1, False, None, 0.5, True, ladder, mock.Mock(), window=window)


class TestReplay(unittest.TestCase):
    def test_second_microbatch_oom_replays_prefix_and_handles_an_oom_during_replay(self):
        model = _TinyModel()
        ladder = mock.Mock(loss_chunk=32)
        seen, window = [], []

        def faulty(m, x, *args, **kwargs):
            seen.append((x.item(), kwargs["preview"]))
            if len(seen) in (2, 3):
                raise torch.cuda.OutOfMemoryError("out of memory")
            return _forward(m, x, *args, **kwargs)

        with mock.patch.object(client.cross_entropy, "_fwl", side_effect=faulty):
            _step(model, 2, window, ladder)
            loss, cards = _step(model, 6, window, ladder)
        self.assertEqual(seen, [(2, True), (6, True), (2, False), (2, False), (6, True)])
        self.assertEqual(cards, [6])
        self.assertEqual(client.trainstep._step_metrics(model, loss)[1], 6)
        self.assertEqual(len(window), 2)
        self.assertEqual(model.ckpt_blocks, 14)
        self.assertEqual(model.weight.grad.item(), 4.0)
        self.assertTrue(model.table.weight.grad.is_sparse)
        expected = torch.zeros(10, 1)
        expected[[2, 6]] = 0.5
        torch.testing.assert_close(model.table.weight.grad.to_dense(), expected)
        ladder.step_down.assert_not_called()

    def test_partial_backward_is_discarded_before_replay(self):
        for serial in (False, True):
            model, window = _TinyModel(), []
            model.serial_cohort_rows = serial
            ladder = mock.Mock(loss_chunk=32)
            with mock.patch.object(client.cross_entropy, "_fwl", side_effect=_forward):
                _step(model, 2, window, ladder)

                handle_box = []

                def fail_once(grad, _hb=handle_box, _m=model):
                    _hb[0].remove()
                    _m.weight.grad.add_(100)
                    raise torch.cuda.OutOfMemoryError("out of memory during backward")

                handle_box.append(model.weight.register_hook(fail_once))
                _step(model, 6, window, ladder)
            self.assertEqual(model.weight.grad.item(), 4.0)
            self.assertEqual(model.table.weight.grad.coalesce().values().sum().item(), 1.0)

    def test_untracked_gradients_cannot_be_silently_discarded(self):
        model, ladder = _TinyModel(), mock.Mock(loss_chunk=32)
        with mock.patch.object(client.cross_entropy, "_fwl", side_effect=_forward):
            _step(model, 2, None, ladder)
        with (
            mock.patch.object(client.cross_entropy, "_fwl", side_effect=torch.cuda.OutOfMemoryError("out of memory")),
            self.assertRaises(client.errors.CohortMemoryAbort),
        ):
            _step(model, 6, None, ladder)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        ladder.step_down.assert_not_called()

    def test_only_the_failing_replica_replays_its_batches(self):
        runner = client.multigpu._MultiGpuMicrobatchRunner.__new__(client.multigpu._MultiGpuMicrobatchRunner)
        primary, replica = _TinyModel(), _TinyModel()
        runner.primary, runner.replicas = primary, [replica]
        runner._workers = [(m, mock.Mock(loss_chunk=32)) for m in (primary, replica)]
        batches = [(n, torch.tensor([[i]]), torch.tensor([[i]]), False) for n, i in enumerate((2, 3, 6, 9))]
        visits = {primary: [], replica: []}

        def faulty(m, x, *args, **kwargs):
            visits[m].append(x.item())
            if m is replica and len(visits[m]) == 2:
                raise torch.cuda.OutOfMemoryError("out of memory")
            return _forward(m, x, *args, **kwargs)

        with ThreadPoolExecutor(2) as runner._pool, mock.patch.object(client.cross_entropy, "_fwl", side_effect=faulty):
            results = runner.run_window(batches, 1, False, None, 0.25, mock.Mock())
        self.assertEqual(visits[primary], [2, 6])
        self.assertEqual(visits[replica], [3, 9, 3, 9])
        self.assertEqual([row[-1] for row in results], [2, 3, 6, 9])
        self.assertEqual(primary.weight.grad.item(), 5.0)
        self.assertEqual(primary.table.weight.grad.coalesce().values().sum().item(), 1.0)
        self.assertTrue(all(p.grad is None for p in replica.parameters()))
