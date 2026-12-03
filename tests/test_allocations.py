"""Deterministic storage regressions, not machine-dependent timing thresholds."""

import unittest
from unittest.mock import patch

import numpy as np

from graphion import Array, Block, C, Ctx, In, N, Out
from graphion.dsp.blocks import Gain
from graphion.profile.numpy_frame import _channels, _storage
from tests.allocation_helpers import (
    ALLOCATION_WORKLOADS,
    PEAK_ALLOWANCE_BYTES,
    check_block_storage,
    check_storage_regression,
    configured_block,
    sample_allocations,
)


class AllocationTests(unittest.TestCase):
    def test_reference_blocks_and_composite_reuse_data_buffers(self):
        for cls, channels, n, repeats in ALLOCATION_WORKLOADS:
            for dtype in (np.float32, np.float64, np.complex64, np.complex128):
                with self.subTest(block=cls.__name__, dtype=dtype):
                    block = configured_block(cls, dtype, channels=channels, n=n)
                    _, storage = check_block_storage(block, repeats=repeats)
                    self.assertTrue(storage["stable_identities"])
                    if cls.__name__ == "OnePoleLowpass":
                        self.assertIn("root._work", storage["buffers"])
                    if cls.__name__ == "GainChain":
                        self.assertEqual(storage["forwarded_outputs_without_boundary_storage"], ["root.y"])
                        self.assertEqual(storage["bytes"], 2 * block.y.nbytes)

    def test_ranged_gain_reuses_setup_views(self):
        class Bank(Block):
            x: Array = In(2 * C, N)

            def build(self):
                self.worker = self.child("worker", Gain())
                self.connect(self, "x", self.worker, "x", channels=slice(C, 2 * C))

        model = Bank()
        model.setup(Ctx(rate=1, n=16384, channels=2))
        model.x = np.ones((4, 16384))
        reader, result = model.worker.x, model.worker.run()
        check_storage_regression(model.worker.run, frame_bytes=result.nbytes)
        self.assertIs(model.worker.x, reader)
        self.assertIs(model.worker.run(), result)

    def test_split_and_assembled_gains_use_one_buffer_across_runs(self):
        class Bank(Block):
            x: Array = In(2 * C, N)
            y: Array = Out(2 * C, N)

            def build(self):
                self.a = self.child("a", Gain(gain=2.0))
                self.b = self.child("b", Gain(gain=3.0))
                entries = []
                for i, stage in enumerate((self.a, self.b)):
                    channels = slice(i * C, (i + 1) * C)
                    self.connect(self, "x", stage, "x", channels=channels)
                    entries.append((stage, "y", channels))
                self.assemble_output("y", entries)

            def process(self):
                self.a.run()
                self.b.run()

        model = Bank()
        with patch.object(_storage, "allocate", wraps=_storage.allocate) as allocate:
            model.setup(Ctx(rate=1, n=16384, channels=2))
            self.assertEqual(allocate.call_count, 1)
            model.x = np.ones((4, 16384))
            result = model.run()
            with patch.object(_channels, "select", side_effect=AssertionError("run created a view")):
                check_storage_regression(model.run, frame_bytes=result.nbytes)
                self.assertIs(model.run(), result)
            self.assertEqual(allocate.call_count, 1)
        np.testing.assert_array_equal(result[:2], np.full((2, 16384), 2.0))
        np.testing.assert_array_equal(result[2:], np.full((2, 16384), 3.0))

    def test_freed_temporary_is_detected_even_when_snapshot_is_empty(self):
        class AllocatingGain(Gain):
            def output(self):
                self.y[...] = self.x * self.gain

        block = configured_block(AllocatingGain, np.float64)
        sample = sample_allocations(block.run)
        self.assertEqual(sample.retained_numpy_blocks, 0)
        self.assertGreaterEqual(sample.peak_extra_bytes, block.y.nbytes)
        with self.assertRaisesRegex(AssertionError, "peak allowance"):
            check_storage_regression(block.run, frame_bytes=block.y.nbytes)

    def test_retained_small_numpy_buffer_is_detected(self):
        class RetainingGain(Gain):
            def output(self):
                super().output()
                self.extra = np.empty(8, dtype=np.float64)

        block = configured_block(RetainingGain, np.float64)
        sample = sample_allocations(block.run)
        self.assertGreater(sample.retained_numpy_blocks, 0)
        self.assertGreaterEqual(sample.retained_numpy_bytes, 64)
        self.assertLess(sample.peak_extra_bytes, PEAK_ALLOWANCE_BYTES)
        with self.assertRaisesRegex(AssertionError, "survives processing"):
            check_storage_regression(block.run, frame_bytes=block.y.nbytes)
