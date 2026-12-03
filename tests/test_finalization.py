import unittest
from unittest.mock import patch

import numpy as np

from graphion import (
    Array,
    Axis,
    Block,
    C,
    Control,
    DtypeError,
    In,
    N,
    Out,
    Param,
    SetupError,
    ShapeError,
    State,
    StorageError,
    UnavailablePortError,
    WiringError,
    resolve_sources,
)
from graphion.profile.numpy_frame import _storage as arrays
from tests.test_connections import Boundary, Scale, Source, context
from tests.typing_helpers import misuse


class Relay(Block):
    # target stays Block-typed, as authors declare it, so tests narrow worker with isinstance where they need a
    # concrete Relay or Scale.
    target: Block = Param()
    x: Array = In(N)
    y: Array = Out(N)

    def build(self):
        self.worker = self.child("worker", self.target)
        self.connect(self, "x", self.worker, "x")
        self.connect(self.worker, "y", self, "y")

    def process(self):
        self.worker.run()


class Fanout(Block):
    x: Array = In(N)
    a_result: Array = Out(N)
    b_result: Array = Out(N)

    def build(self):
        self.a = self.child("a", Relay(target=Relay(target=Scale(gain=2.0))))
        self.b = self.child("b", Relay(target=Relay(target=Scale(gain=3.0))))
        self.connect(self, "x", self.a, "x")
        self.connect(self, "x", self.b, "x")
        self.connect(self.a, "y", self, "a_result")
        self.connect(self.b, "y", self, "b_result")

    def process(self):
        self.a.run()
        self.b.run()


def readers(model):
    return (model, model.a, model.a.worker, model.a.worker.worker, model.b, model.b.worker, model.b.worker.worker)


class FinalizationTests(unittest.TestCase):
    def test_nested_sliced_external_readers_switch_together(self):
        class Bank(Block):
            x: Array = In(8)

        model = Bank()
        outer = model.child("outer", Boundary())
        inner = outer.child("inner", Scale())
        same = model.child("same", Scale())
        model.connect(model, "x", outer, "x", channels=slice(2, 6))
        outer.connect(outer, "x", inner, "x", channels=slice(0, 4))
        model.connect(model, "x", same, "x", channels=slice(2, 6))
        model.setup(context())
        for previous in (None, np.arange(16.0)[::2]):
            if previous is not None:
                model.x = previous
            with self.assertRaisesRegex(ShapeError, "expected shape"):
                model.x = np.ones(7)
            for reader in (outer, inner, same):
                if previous is None:
                    with self.assertRaisesRegex(UnavailablePortError, "x"):
                        _ = reader.x
                else:
                    self.assertIs(reader.x, same.x)
                    np.testing.assert_array_equal(reader.x, previous[2:6])
                    self.assertTrue(np.shares_memory(reader.x, previous))
        model.x = np.full(8, 9.0)
        self.assertIs(inner.x, same.x)
        np.testing.assert_array_equal(inner.x, np.full(4, 9.0))

    def test_view_failure_on_second_range_preserves_all_external_readers(self):
        class FailingSlice(np.ndarray):
            def __getitem__(self, key):
                if isinstance(key, slice) and key.start == 2:
                    raise RuntimeError("second range unavailable")
                return super().__getitem__(key)

        class Bank(Block):
            x: Array = In(6)

        bank = Bank()
        first, second = bank.child("first", Scale()), bank.child("second", Scale())
        bank.connect(bank, "x", first, "x", channels=slice(0, 4))
        bank.connect(bank, "x", second, "x", channels=slice(2, 6))
        bank.setup(context())
        bad = np.zeros(6).view(FailingSlice)
        with self.assertRaisesRegex(RuntimeError, "second range"):
            bank.x = bad
        for reader in (bank, first, second):
            with self.assertRaisesRegex(UnavailablePortError, "x"):
                _ = reader.x
        bank.x = np.arange(6.0)
        previous = (bank.x, first.x, second.x)
        with self.assertRaisesRegex(RuntimeError, "second range"):
            bank.x = bad
        for reader, view in zip((bank, first, second), previous, strict=True):
            self.assertIs(reader.x, view)

    def test_literal_and_symbolic_self_wiring_checks_use_row_intervals(self):
        # Empty trailing dimensions make byte-overlap checks vacuous.
        class Stage(Block):
            x: Array = In(2, 0)
            y: Array = Out(2, 0)

        class Bank(Block):
            x: Array = In(2, 0)
            y: Array = Out(4, 0)

        for start, same, symbolic in [(0, True, False), (C, True, True), (2, False, False), (2 * C, False, True)]:
            root = Block()
            bank = root.child("bank", Bank())
            a, b = bank.child("a", Stage()), bank.child("b", Stage())
            bank.assemble_output("y", [(a, "y", slice(0, 2)), (b, "y", slice(2, 4))])
            bank.connect(bank, "x", a, "x")
            stop = 3 * C if same and symbolic else 2 if same else 4
            root.connect(bank, "y", bank, "x", channels=slice(start, stop))
            if same and not symbolic:
                with self.assertRaisesRegex(WiringError, "own output writer"):
                    root.build()
            else:
                root.build()
                if same:
                    with self.assertRaisesRegex(WiringError, "own output writer"):
                        root.setup(context())
                else:
                    root.setup(context())
                    self.assertEqual(a.x.shape, (2, 0))

    def test_build_rejects_self_reads_that_no_valid_symbolic_range_avoids(self):
        hooks = []

        class Stage(Block):
            x: Array = In(C, 0)
            y: Array = Out(C, 0)
            z: Array = Out(C, 0)

            def setup(self, ctx):
                hooks.append(self)

        class Wide(Stage):
            x: Array = In(2 * C, 0)

        class Halves(Stage):
            y: Array = Out(2, 0)
            z: Array = Out(2, 0)

        class Bank(Block):
            x: Array = In(C, 0)
            y: Array = Out(2 * C, 0)

        class WideBank(Bank):
            x: Array = In(2 * C, 0)

        class SoloBank(Bank):
            y: Array = Out(C, 0)

        class FourBank(Bank):
            y: Array = Out(4, 0)

        class Relay(Block):
            x: Array = In(C, 0)
            low: Array = Out(2, 0)

        def placed_pair(root, stage, ranges, reader):
            bank = root.child("bank", Bank())
            bank.child("stage", stage)
            bank.assemble_output("y", [(stage, "y", ranges[0]), (stage, "z", ranges[1])])
            bank.connect(bank, "x", stage, "x")
            root.connect(bank, "y", bank, "x", channels=reader)

        symbolic_halves = (slice(0, C), slice(C, 2 * C))

        def direct(root):
            stage = root.child("stage", Stage())
            root.connect(stage, "y", stage, "x", channels=slice(0, C))

        def symbolic_reader(root):
            placed_pair(root, Stage(), symbolic_halves, slice(C, 2 * C))

        def literal_reader(root):
            # The reader's rows are known; only the placements wait for a context.
            placed_pair(root, Stage(), symbolic_halves, slice(0, 1))

        def half_known_reader(root):
            # Every valid read starts in z, but proving that needs interval reasoning,
            # so the error names the block rather than guess an output.
            placed_pair(root, Halves(), (slice(0, 2), slice(2, 4)), slice(2, 2 * C))

        def whole_read(root):
            bank = root.child("bank", WideBank())
            a, b = bank.child("a", Wide()), bank.child("b", Stage())
            bank.assemble_output("y", [(a, "y", slice(0, C)), (b, "y", slice(C, 2 * C))])
            bank.connect(bank, "x", a, "x")
            root.connect(bank, "y", bank, "x")

        def sole_output(root):
            # One unresolved slot leads to one output, so the error can name it.
            bank = root.child("bank", SoloBank())
            stage = bank.child("stage", Stage())
            bank.assemble_output("y", [(stage, "y", slice(0, C))])
            bank.connect(bank, "x", stage, "x")
            root.connect(bank, "y", bank, "x", channels=slice(0, 1))

        def bounded_reader(root, low=slice(0, 2), reader=slice(0, C)):
            # relay.low exposes only a's rows, so every valid subslice of it reads a.y.
            relay = root.child("relay", Relay())
            bank = relay.child("bank", FourBank())
            a, b = bank.child("a", Halves()), bank.child("b", Halves())
            bank.assemble_output("y", [(a, "y", slice(0, 2)), (b, "y", slice(2, 4))])
            relay.connect(bank, "y", relay, "low", channels=low)
            relay.connect(relay, "x", bank, "x")
            bank.connect(bank, "x", a, "x")
            root.connect(relay, "low", relay, "x", channels=reader)

        block_only = r"own output writer in root/bank/stage \(.*\); unresolved ranges decide which output$"
        for wiring, message in [
            (direct, r"own output writer root/stage \(.*Stage\)\.y$"),
            (symbolic_reader, block_only),
            (literal_reader, block_only),
            (half_known_reader, block_only),
            (whole_read, r"own output writer root/bank/a \(.*Wide\)\.y$"),
            (sole_output, r"own output writer root/bank/stage \(.*Stage\)\.y$"),
            (bounded_reader, r"own output writer root/relay/bank/a \(.*Halves\)\.y$"),
        ]:
            root = Block()
            wiring(root)
            with self.subTest(wiring=wiring.__name__), self.assertRaisesRegex(WiringError, message):
                root.setup(context())
            self.assertEqual(hooks, [])
            self.assertEqual(root.describe()["topology"], "open")

        # A bound that straddles two producers leaves the choice to setup's resolved
        # rows. Here they select b's first row, so a reads its sibling and setup succeeds.
        root = Block()
        bounded_reader(root, low=slice(1, 3), reader=slice(C, 2 * C))
        root.build()
        root.setup(context())

    def test_placed_output_conflicts_at_first_known_binding(self):
        class Binder(Source):
            def setup(self, ctx):
                self.bind_output("y", np.empty(ctx.n))
                raise AssertionError("bind_output accepted an already placed output")

        model = Boundary()
        source = model.child("source", Source())
        source.bind_output("y", np.empty(4))
        with self.assertRaisesRegex(StorageError, "supplied storage"):
            model.assemble_output("y", [(source, "y", slice(0, 4))])
        self.assertEqual(model.connections, ())

        for order in ("before build", "after build", "setup body"):
            model = Boundary()
            relay = model.child("relay", Boundary())
            leaf = relay.child("leaf", Binder() if order == "setup body" else Source())
            relay.connect(leaf, "y", relay, "y")
            model.assemble_output("y", [(relay, "y", slice(0, 4))])
            if order == "before build":
                leaf.bind_output("y", np.empty(4))
                with self.assertRaisesRegex(StorageError, "supplied storage"):
                    model.build()
            else:
                model.build()
                with self.assertRaisesRegex(StorageError, "placed"):
                    if order == "after build":
                        leaf.bind_output("y", np.empty(4))
                    else:
                        model.setup(context())

    def test_nested_assembly_caches_only_its_rows_and_keeps_output_order(self):
        class Leaf(Block):
            y: Array = Out(1, N)

        class Pair(Block):
            y: Array = Out(2, N)

            def process(self):
                pass

        class Triple(Block):
            first: Array = Out()
            y: Array = Out(Axis("width"), N)

            @property
            def width(self):
                return self.children["pair"].port_spec("y").shape[0] + 1

            def setup(self, ctx):
                self.children["pair"].setup(ctx)

            def process(self):
                pass

        model = Triple()
        pair = model.child("pair", Pair())
        a, b = pair.child("a", Leaf()), pair.child("b", Leaf())
        first = model.child("first_leaf", Leaf())
        pair.assemble_output("y", [(b, "y", slice(1, 2)), (a, "y", slice(0, 1))])
        model.assemble_output("y", [(first, "y", slice(0, 1)), (pair, "y", slice(1, 3))])
        model.setup(context())
        for i, leaf in enumerate((first, a, b)):
            leaf.y.fill(i)
        result = model.run()
        self.assertIs(result, model.run())
        self.assertIs(result[1], model.y)
        self.assertIs(pair.run(), pair.y)
        self.assertFalse(pair.y.flags.writeable)
        np.testing.assert_array_equal(pair.y, model.y[1:])
        self.assertTrue(np.shares_memory(pair.y, model.y))
        self.assertIs(a.y.base, first.y.base)
        self.assertIs(b.y.base, first.y.base)
        self.assertIsInstance(first.y.base, np.ndarray)
        self.assertEqual(model.y.shape, (3, 4))
        records = resolve_sources(model, model, "y", channels=slice(1, 3))
        self.assertEqual([(r.block, r.channels) for r in records], [(a, (1, 2)), (b, (2, 3))])

    def test_assembly_writer_validates_width_trailing_shape_and_dtype(self):
        class Bank(Block):
            y: Array = Out(2, N)

        class First(Block):
            y: Array = Out(1, N)

        class TooWide(Block):
            y: Array = Out(2, N)

        class DifferentFrame(Block):
            y: Array = Out(1, 2 * N)

        class DifferentDtype(Block):
            y: Array = Out(1, N, dtype=np.complex128)

        for bad, error, message in [
            (TooWide(), ShapeError, "leading size"),
            (DifferentFrame(), ShapeError, "trailing shapes"),
            (DifferentDtype(), DtypeError, "dtypes differ"),
        ]:
            bank = Bank()
            a, b = bank.child("a", First()), bank.child("b", bad)
            bank.assemble_output("y", [(a, "y", slice(0, 1)), (b, "y", slice(1, 2))])
            with self.subTest(case=type(b).__name__), self.assertRaisesRegex(error, message):
                bank.setup(context())

    def test_nested_fanout_reuses_input_view_and_producer_storage(self):
        model = Fanout()
        original = np.arange(4.0)
        model.x = original
        input_view = model.x
        with (
            patch.object(arrays, "allocate", wraps=arrays.allocate) as allocate,
            patch.object(arrays, "readonly_view", wraps=arrays.readonly_view) as export,
        ):
            model.setup(context())
            self.assertEqual(allocate.call_count, 2)  # The two leaf outputs only.
            self.assertEqual(export.call_count, 2)
        for reader in readers(model):
            self.assertIs(reader.x, input_view)
            self.assertFalse(reader.x.flags.writeable)
        result = model.run()
        np.testing.assert_array_equal(result[0], original * 2)
        np.testing.assert_array_equal(result[1], original * 3)
        assert isinstance(model.a.worker, Relay) and isinstance(model.b.worker, Relay)
        self.assertIs(result[0], model.a.worker.worker.run())
        self.assertIs(result[1], model.b.worker.worker.run())

    def test_missing_inputs_name_the_consumer_and_binding_clears_all_readers(self):
        model = Fanout()
        model.setup(context())
        assert isinstance(model.a.worker, Relay)
        for node, path in [(model, "root"), (model.a, "root/a"), (model.a.worker.worker, "root/a/worker/worker")]:
            with self.assertRaisesRegex(UnavailablePortError, path + r" .*unset inputs: x"):
                node.run()
        original = np.arange(4.0)
        with patch.object(arrays, "readonly_view", wraps=arrays.readonly_view) as views:
            model.x = original
            self.assertEqual(views.call_count, 1)
        for node in readers(model):
            self.assertIs(node.x, model.x)
        np.testing.assert_array_equal(model.run()[0], original * 2)
        for node in readers(model)[1:]:
            with self.assertRaises(WiringError):
                node.x = original

    def test_rebinding_updates_nested_fanout_atomically(self):
        model = Fanout()
        model.setup(context())
        original = np.arange(4.0)
        model.x = original
        previous = model.x
        model.run()
        assert isinstance(model.a.worker, Relay) and isinstance(model.a.worker.worker, Scale)
        for value, error, message in [
            (np.ones(3), ShapeError, "expected shape"),
            (np.ones(4, dtype=np.float32), DtypeError, "expected dtype"),
            (model.a.worker.worker.y, StorageError, "storage overlaps"),
            (None, DtypeError, "expected a NumPy ndarray"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(error, message):
                model.x = misuse(value) if value is None else value
            for node in readers(model):
                self.assertIs(node.x, previous)
            np.testing.assert_array_equal(model.run()[0], original * 2)
        replacement = np.full(4, 7.0)
        with (
            patch.object(arrays, "readonly_view", side_effect=RuntimeError("view failure")),
            self.assertRaisesRegex(RuntimeError, "view failure"),
        ):
            model.x = replacement
        for node in readers(model):
            self.assertIs(node.x, previous)
        model.x = replacement
        for node in readers(model):
            self.assertIs(node.x, model.x)
            self.assertIsNot(node.x, previous)
        np.testing.assert_array_equal(previous, original)
        np.testing.assert_array_equal(model.run()[1], replacement * 3)

    def test_run_reset_and_same_object_binding_do_not_repeat_checks_or_views(self):
        model = Fanout()
        original = np.arange(4.0)
        model.x = original
        model.setup(context())
        view, results = model.x, model.run()
        with (
            patch.object(arrays, "validate_input_storage", side_effect=AssertionError("overlap")),
            patch.object(arrays, "readonly_view", side_effect=AssertionError("view")),
            patch.object(arrays, "allocate", side_effect=AssertionError("allocation")),
            patch.object(Block, "_check_self_wiring", side_effect=AssertionError("endpoint traversal")),
        ):
            model.x = original
            original.fill(4)
            self.assertIs(model.run(), results)
            model.reset()
            self.assertIs(model.run(), results)
        for node in readers(model):
            self.assertIs(node.x, view)
        np.testing.assert_array_equal(results[0], np.full(4, 8.0))
        self.assertTrue(original.flags.writeable)
        assert isinstance(model.a.worker, Relay) and isinstance(model.a.worker.worker, Scale)
        self.assertTrue(model.a.worker.worker.y.flags.writeable)

    def test_build_wiring_resolves_nested_inputs_in_either_registration_order(self):
        for reverse in (False, True):
            for source_kind in ("external", "producer"):

                class Parent(Block):
                    x: Array = In(N)
                    _reverse = reverse
                    _source_kind = source_kind

                    def build(self):
                        self.branch = Relay(target=Relay(target=Scale(gain=2.0)))
                        self.source = Source(value=7.0)
                        children = [("branch", self.branch), ("source", self.source)]
                        for name, child in reversed(children) if self._reverse else children:
                            self.child(name, child)
                        if self._source_kind == "external":
                            self.connect(self, "x", self.branch, "x")
                        else:
                            self.connect(self.source, "y", self.branch, "x")

                    def setup(self, ctx):
                        if self._source_kind == "external":
                            self.x = np.full(4, 5.0)

                with self.subTest(reverse=reverse, source=source_kind):
                    model = Parent()
                    model.x = np.ones(4)
                    model.setup(context())
                    assert isinstance(model.branch.worker, Relay) and isinstance(model.branch.worker.worker, Scale)
                    if source_kind == "external":
                        for node in (model.branch, model.branch.worker, model.branch.worker.worker):
                            self.assertIs(node.x, model.x)
                        np.testing.assert_array_equal(model.branch.run(), np.full(4, 10.0))
                    else:
                        view = model.source.run()
                        for node in (model.branch, model.branch.worker, model.branch.worker.worker):
                            self.assertIs(node.x, view)
                        np.testing.assert_array_equal(model.branch.run(), np.full(4, 14.0))

    def test_ancestor_cannot_wire_nested_boundary_during_setup(self):
        class Parent(Block):
            x: Array = In(N)

            def build(self):
                self.branch = self.child("branch", Relay(target=Relay(target=Scale())))

            def setup(self, ctx):
                self.branch.setup(ctx)
                self.connect(self, "x", self.branch, "x")

        model = Parent()
        with self.assertRaisesRegex(WiringError, "before build"):
            model.setup(context())
        self.assertEqual(model.connections, ())

    def test_each_consumer_requires_only_its_own_external_sources(self):
        class Model(Block):
            active: Array = In(N)
            unused: Array = In(N)

        model = Model()
        a = model.child("a", Relay(target=Scale()))
        b = model.child("b", Relay(target=Scale()))
        model.connect(model, "active", a, "x")
        model.connect(model, "unused", b, "x")
        model.setup(context())
        model.active = np.full(4, 3.0)
        np.testing.assert_array_equal(a.run(), np.full(4, 6.0))
        with self.assertRaisesRegex(UnavailablePortError, "root/b.*unset inputs: x"):
            b.run()
        model.unused = np.full(4, 5.0)
        np.testing.assert_array_equal(b.run(), np.full(4, 10.0))
        np.testing.assert_array_equal(a.run(), np.full(4, 6.0))

    def test_multiple_consumer_ports_track_distinct_and_shared_slots(self):
        class Add(Block):
            a: Array = In(N)
            b: Array = In(N)
            y: Array = Out(N)

            def process(self):
                np.add(self.a, self.b, out=self.y)

        class Model(Block):
            x: Array = In(N)
            z: Array = In(N)

        for shared in (False, True):
            model = Model()
            child = model.child("adder", Add())
            model.connect(model, "x", child, "a")
            model.connect(model, "x" if shared else "z", child, "b")
            model.setup(context())
            model.x = np.full(4, 2.0)
            if not shared:
                with self.assertRaisesRegex(UnavailablePortError, "root/adder.*unset inputs: b"):
                    child.run()
                model.z = np.full(4, 3.0)
            np.testing.assert_array_equal(child.run(), np.full(4, 4.0 if shared else 5.0))

    def test_self_alias_through_nested_composite_boundaries_is_rejected(self):
        root = Block()
        model = root.child("model", Relay(target=Relay(target=Scale())))
        root.connect(model, "y", model, "x")
        for operation in (root.build, lambda: root.setup(context()), lambda: root.setup(context())):
            with self.assertRaisesRegex(WiringError, r"root/model/worker/worker.*\.x.*own output writer.*\.y"):
                operation()
            self.assertFalse(root._tree.failed)
            self.assertEqual(root.describe()["topology"], "open")
        assert isinstance(model.worker, Relay)
        for block in (root, model, model.worker, model.worker.worker):
            for operation in (block.run, block.reset):
                with self.assertRaises(SetupError):
                    operation()

    def test_nested_sibling_feedback_stops_resolution_at_producers(self):
        for reverse in (False, True):
            root = Block()
            a, b = Relay(target=Scale(gain=2.0)), Relay(target=Scale(gain=3.0))
            children = [("a", a), ("b", b)]
            for name, child in reversed(children) if reverse else children:
                root.child(name, child)
            root.connect(a, "y", b, "x")
            root.connect(b, "y", a, "x")
            root.setup(context())
            assert isinstance(a.worker, Scale) and isinstance(b.worker, Scale)
            self.assertIs(a.worker.x, b.y)
            self.assertIs(b.worker.x, a.y)

    def test_root_rejects_overlapping_supplied_siblings_without_deduplication(self):
        for identical in (False, True):
            root = Block()
            a, b = root.child("a", Source()), root.child("b", Source())
            storage = np.empty(5)
            first = storage[:4]
            a.bind_output("y", first)
            b.bind_output("y", first if identical else storage[1:])
            with self.assertRaisesRegex(StorageError, "storage overlaps: root/a.*root/b"):
                root.setup(context())
            for child in (a, b):
                with self.assertRaises(SetupError):
                    child.run()

    def test_connected_consumer_output_must_not_overlap_source_storage(self):
        root = Block()
        source = root.child("source", Source())
        consumer = root.child("consumer", Relay(target=Scale()))
        storage = np.empty(4)
        source.bind_output("y", storage)
        consumer.worker.bind_output("y", storage)
        root.connect(source, "y", consumer, "x")
        with self.assertRaisesRegex(StorageError, "root/source.*root/consumer/worker"):
            root.setup(context())

    def test_external_input_prebound_before_setup_cannot_alias_descendant_output(self):
        model = Fanout()
        storage = np.ones(4)
        model.x = storage
        assert isinstance(model.a.worker, Relay) and isinstance(model.b.worker, Relay)
        model.b.worker.worker.bind_output("y", storage)
        with self.assertRaisesRegex(StorageError, r"external input.*root/b/worker/worker.*\(Out\)"):
            model.setup(context())
        with self.assertRaises(SetupError):
            model.a.worker.worker.run()

    def test_late_external_input_cannot_alias_descendant_state(self):
        class Memory(Block):
            memory: Array = State(N, default=0.0)

        class Root(Block):
            x: Array = In(N)

            def build(self):
                self.branch = self.child("branch", Block())
                self.memory = self.branch.child("memory", Memory())

            def setup(self, ctx):
                self.branch.setup(ctx)
                self.x = self.memory.memory

        root = Root()
        with self.assertRaisesRegex(StorageError, r"external input.*root/branch/memory.*\(State\)"):
            root.setup(context())

    def test_supplied_output_cannot_alias_state_in_another_subtree(self):
        class Memory(Block):
            state: Array = State(N, default=0.0)

        class Root(Block):
            def build(self):
                self.memory = self.child("memory", Memory())
                self.writer = self.child("writer", Source())

            def setup(self, ctx):
                self.memory.setup(ctx)
                self.writer.bind_output("y", self.memory.state)

        with self.assertRaisesRegex(StorageError, r"root/writer.*\(Out\).*root/memory.*\(State\)"):
            Root().setup(context())

    def test_child_external_rebinding_checks_root_and_sibling_writers(self):
        class Root(Block):
            state: Array = State(N, default=0.0)

        root = Root()
        consumer = root.child("consumer", Relay(target=Scale()))
        producer = root.child("producer", Source())
        root.setup(context())
        original = np.arange(4.0)
        consumer.x = original
        view = consumer.x
        assert isinstance(consumer.worker, Scale)
        for candidate in (root.state, producer.y, consumer.worker.y):
            with self.assertRaises(StorageError):
                consumer.x = candidate
            self.assertIs(consumer.x, view)
            self.assertIs(consumer.worker.x, view)
        np.testing.assert_array_equal(consumer.run(), original * 2)

    def test_interleaved_tree_storage_and_bounded_overlap_checks(self):
        model = Fanout()
        bank = np.empty(12)
        assert isinstance(model.a.worker, Relay) and isinstance(model.b.worker, Relay)
        model.a.worker.worker.bind_output("y", bank[::3])
        model.b.worker.worker.bind_output("y", bank[1::3])
        source = bank[2::3]
        source.fill(5)
        model.x = source
        model.setup(context())
        result = model.run()
        np.testing.assert_array_equal(result[0], np.full(4, 10.0))
        np.testing.assert_array_equal(result[1], np.full(4, 15.0))
        view = model.x
        candidate = source.view()  # New identity, with disjoint but interleaved bytes.
        with patch.object(np, "shares_memory", side_effect=np.exceptions.TooHardError) as exact:
            with self.assertRaisesRegex(StorageError, "work limit.*external input.*root/a"):
                model.x = candidate
            self.assertGreater(exact.call_args.kwargs["max_work"], 0)
        for node in readers(model):
            self.assertIs(node.x, view)
        model.x = candidate
        for node in readers(model):
            self.assertIs(node.x, model.x)
        with self.assertRaisesRegex(StorageError, "storage overlaps"):
            model.x = bank[::3]

    def test_failed_first_bind_keeps_all_forwarded_consumers_unready(self):
        model = Fanout()
        model.setup(context())
        assert isinstance(model.b.worker, Relay) and isinstance(model.b.worker.worker, Scale)
        with self.assertRaises(StorageError):
            model.x = model.b.worker.worker.y
        for node in readers(model):
            with self.assertRaises(UnavailablePortError):
                _ = node.x
            with self.assertRaises(UnavailablePortError):
                node.run()

    def test_scalar_control_forwarding_needs_only_explicit_execution(self):
        class Controlled(Relay):
            gain: float = Control(default=1.0)

            def process(self):
                assert isinstance(self.worker, Scale)
                self.worker.gain = self.gain
                self.worker.run()

        model = Controlled(target=Scale())
        model.setup(context())
        model.x = np.arange(4.0)
        result = model.run()
        np.testing.assert_array_equal(result, np.arange(4.0))
        model.gain = 3.0
        self.assertIs(model.run(), result)
        assert isinstance(model.worker, Scale)
        self.assertEqual(model.worker.gain, 3.0)
        np.testing.assert_array_equal(result, np.arange(4.0) * 3)
        model.reset()
        self.assertEqual(model.gain, 3.0)
        self.assertIs(model.run(), result)
