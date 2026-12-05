import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import numpy as np

from examples.ddc.ddc_tb import ADC_RATE
from examples.ddc.ddc_tb import Testbench as DdcTestbench
from graphion import (
    Array,
    Block,
    BlockError,
    C,
    Control,
    Ctx,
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
    resolve_endpoint,
    resolve_sources,
    walk_blocks,
)
from graphion.profile.numpy_frame import _storage as arrays
from graphion.profile.numpy_frame import _wiring as wiring
from tests.typing_helpers import misuse


def context():
    return Ctx(rate=8, n=4, channels=1)


class Source(Block):
    value: float = Control(default=1.0)
    calls: int = State(default=0)
    y: Array = Out(N)

    def process(self):
        self.calls += 1
        self.y.fill(self.value)


class Scale(Block):
    gain: float = Control(default=2.0)
    x: Array = In(N)
    y: Array = Out(N)

    def process(self):
        np.multiply(self.x, self.gain, out=self.y)


class Boundary(Block):
    x: Array = In(N)
    y: Array = Out(N)


class Forward(Block):
    supplied: Block = Param()
    y: Array = Out(N)

    def build(self):
        self.producer = self.child("producer", self.supplied)
        self.connect(self.producer, "y", self, "y")

    def process(self):
        self.producer.run()


class ConnectionTests(unittest.TestCase):
    def test_three_patterns_have_immutable_ordered_records(self):
        parent = Boundary()
        a = parent.child("a", Scale())
        b = parent.child("b", Scale())
        endpoints = [(parent, "x", a, "x"), (a, "y", b, "x"), (b, "y", parent, "y")]
        for edge in endpoints:
            parent.connect(*edge)
        records = parent.connections
        self.assertIsInstance(records, tuple)
        for record, (source, source_port, destination, destination_port) in zip(records, endpoints, strict=False):
            self.assertIs(record.source_block, source)
            self.assertIs(record.destination_block, destination)
            self.assertEqual(record.source_port, source_port)
            self.assertEqual(record.destination_port, destination_port)
            with self.assertRaises(FrozenInstanceError):
                record.source_port = "other"
        with self.assertRaisesRegex(AttributeError, "has no setter"):
            misuse(parent).connections = ()
        with self.assertRaisesRegex(TypeError, "does not support item assignment"):
            misuse(records)[0] = records[1]
        parent.setup(context())
        self.assertIs(parent.connections, records)
        self.assertTrue(np.shares_memory(parent.y, b.y))
        self.assertFalse(parent.y.flags.writeable)

    def test_invalid_endpoints_and_patterns_leave_records_unchanged(self):
        parent = Boundary()
        child = parent.child("child", Scale())
        grandchild = child.child("grandchild", Scale())
        outsider = Scale()
        cases = [
            (outsider, "y", child, "x"),
            (grandchild, "y", child, "x"),
            (child, "y", outsider, "x"),
            (object(), "y", child, "x"),
            (child, "gain", parent, "y"),
            (parent, "missing", child, "x"),
            (parent, [], child, "x"),
            (child, "y", parent, None),
            (parent, "x", parent, "y"),
            (parent, "y", child, "x"),
            (child, "x", parent, "y"),
            (child, "y", parent, "x"),
            (parent, "x", child, "y"),
            (child, "y", child, "y"),
        ]
        for edge in cases:
            with self.subTest(edge=edge), self.assertRaises(WiringError) as caught:
                parent.connect(*edge)
            self.assertIsInstance(caught.exception, BlockError)
            self.assertEqual(parent.connections, ())
        # Rejected records did not reserve either valid destination.
        parent.connect(parent, "x", child, "x")
        parent.connect(child, "y", parent, "y")
        self.assertEqual(len(parent.connections), 2)

    def test_duplicate_sources_are_rejected_and_fanout_is_shared(self):
        parent = Block()
        source = parent.child("source", Source(value=3.0))
        a = parent.child("a", Scale(gain=2.0))
        b = parent.child("b", Scale(gain=4.0))
        parent.connect(source, "y", a, "x")
        original = parent.connections
        for producer in (source, b):
            with self.assertRaises(WiringError):
                parent.connect(producer, "y", a, "x")
            self.assertIs(parent.connections, original)
        parent.connect(source, "y", b, "x")
        parent.setup(context())
        export = source.run()
        self.assertIs(a.x, export)
        self.assertIs(b.x, export)
        self.assertFalse(export.flags.writeable)
        self.assertTrue(source.y.flags.writeable)
        np.testing.assert_array_equal(a.run(), np.full(4, 6.0))
        np.testing.assert_array_equal(b.run(), np.full(4, 12.0))
        self.assertEqual(source.calls, 1)  # Reading a source never schedules it.

    def test_sibling_connections_work_in_either_registration_order(self):
        for reverse in (False, True):
            parent = Block()
            source, consumer = Source(value=5.0), Scale(gain=3.0)
            children = [("source", source), ("consumer", consumer)]
            for name, child in reversed(children) if reverse else children:
                parent.child(name, child)
            parent.connect(source, "y", consumer, "x")
            parent.setup(context())
            # Setup allocates storage without running the producer.
            self.assertEqual(source.calls, 0)
            output = source.run()
            self.assertIs(consumer.x, output)
            np.testing.assert_array_equal(consumer.run(), np.full(4, 15.0))

    def test_parent_wires_children_before_explicit_setup(self):
        class Parent(Block):
            def build(self):
                self.consumer = self.child("consumer", Scale(gain=3.0))
                self.source = self.child("source", Source(value=2.0))
                self.connect(self.source, "y", self.consumer, "x")

            def setup(self, ctx):
                self.consumer.setup(ctx)
                self.source.setup(ctx)

        parent = Parent()
        parent.setup(context())
        export = parent.source.run()
        self.assertIs(parent.consumer.x, export)
        np.testing.assert_array_equal(parent.consumer.run(), np.full(4, 6.0))

    def test_parent_cannot_wire_explicitly_configured_children_in_setup(self):
        class Parent(Block):
            def build(self):
                self.consumer = self.child("consumer", Scale())
                self.source = self.child("source", Source())

            def setup(self, ctx):
                self.consumer.setup(ctx)
                self.source.setup(ctx)
                self.connect(self.source, "y", self.consumer, "x")

        parent = Parent()
        with self.assertRaisesRegex(WiringError, "before build"):
            parent.setup(context())
        self.assertEqual(parent.connections, ())

    def test_external_input_conflict_preserves_original_binding(self):
        parent = Block()
        source = parent.child("source", Source())
        consumer = parent.child("consumer", Scale())
        source_array = np.arange(4.0)
        consumer.x = source_array
        before = consumer.x
        with self.assertRaisesRegex(WiringError, "already has an external input"):
            parent.connect(source, "y", consumer, "x")
        self.assertIs(consumer.x, before)
        self.assertEqual(parent.connections, ())
        parent.setup(context())
        self.assertIs(consumer.x, before)
        np.testing.assert_array_equal(consumer.run(), source_array * 2)

    def test_connected_input_assignment_is_rejected_before_and_after_setup(self):
        parent = Boundary()
        source = parent.child("source", Source())
        fixed = parent.child("fixed", Scale())
        forwarded = parent.child("forwarded", Scale())
        parent.connect(source, "y", fixed, "x")
        parent.connect(parent, "x", forwarded, "x")
        for child in (fixed, forwarded):
            with self.assertRaises(WiringError):
                child.x = np.zeros(4)
        parent.setup(context())
        original = fixed.x
        for value in (original, np.ones(4), None):
            with self.assertRaisesRegex(WiringError, "cannot assign to a connected input"):
                fixed.x = misuse(value)
            self.assertIs(fixed.x, original)
        with self.assertRaises(WiringError):
            forwarded.x = np.ones(4)

    def test_late_or_reset_time_wiring_is_rejected(self):
        test = self

        class Parent(Block):
            def build(self):
                self.source = self.child("source", Source())
                self.consumer = self.child("consumer", Scale())

            def reset(self):
                with test.assertRaises(WiringError):
                    self.connect(self.source, "y", self.consumer, "x")

        parent = Parent()
        parent.setup(context())
        parent.reset()
        with self.assertRaises(WiringError):
            parent.connect(parent.source, "y", parent.consumer, "x")
        self.assertEqual(parent.connections, ())
        with self.assertRaises(UnavailablePortError):
            parent.consumer.run()

        failed = Parent()
        with self.assertRaises(SetupError):
            failed.setup(None)
        with self.assertRaises(WiringError):
            failed.connect(failed.source, "y", failed.consumer, "x")

    def test_all_connection_patterns_validate_shape_and_dtype(self):
        def node(length, dtype):
            class Node(Block):
                x: Array = In(length, dtype=dtype)
                y: Array = Out(length, dtype=dtype)

            return Node()

        for length, dtype, error in [(3, np.float64, ShapeError), (2, np.float32, DtypeError)]:
            for pattern in ("input", "sibling", "output"):
                with self.subTest(pattern=pattern, error=error):
                    parent = node(2, np.float64)
                    source = parent.child("source", node(2, np.float64))
                    different = parent.child("different", node(length, dtype))
                    if pattern == "input":
                        parent.connect(parent, "x", different, "x")
                    elif pattern == "sibling":
                        parent.connect(source, "y", different, "x")
                    else:
                        parent.connect(different, "y", parent, "y")
                    with self.assertRaisesRegex(error, "connection .* differ"):
                        parent.setup(context())
                    for child in (parent, source, different):
                        with self.assertRaises(SetupError):
                            child.run()

    def test_nested_forwarding_reuses_one_buffer_and_one_export(self):
        source = Source(value=3.0)
        inner = Forward(supplied=source)
        outer = Forward(supplied=inner)
        with self.assertRaises(UnavailablePortError):
            _ = outer.y
        with (
            patch.object(arrays, "allocate", wraps=arrays.allocate) as allocate,
            patch.object(arrays, "readonly_view", wraps=arrays.readonly_view) as export,
        ):
            outer.setup(context())
            self.assertEqual(allocate.call_count, 1)
            self.assertEqual(export.call_count, 1)
        view = outer.run()
        self.assertIs(view, outer.y)
        self.assertIs(view, inner.y)
        self.assertIs(view, source.run())
        self.assertIsNot(view, source.y)
        self.assertTrue(np.shares_memory(view, source.y))
        self.assertFalse(view.flags.writeable)
        with self.assertRaises(ValueError):
            outer.y[:] = 7
        with (
            patch.object(arrays, "allocate", side_effect=AssertionError("run allocation")),
            patch.object(arrays, "readonly_view", side_effect=AssertionError("run export")),
        ):
            self.assertIs(outer.run(), view)
            outer.reset()
            self.assertIs(outer.y, view)
            self.assertIs(outer.run(), view)

    def test_forwarded_result_changes_when_direct_producer_runs(self):
        source = Source(value=2.0)
        parent = Forward(supplied=Forward(supplied=source))
        parent.setup(context())
        view = parent.run()
        saved = view.copy()
        source.value = 7.0
        self.assertIs(source.run(), view)
        np.testing.assert_array_equal(view, np.full(4, 7.0))
        np.testing.assert_array_equal(saved, np.full(4, 2.0))
        parent.reset()
        self.assertIs(parent.y, view)
        np.testing.assert_array_equal(parent.run(), np.full(4, 7.0))

    def test_sibling_source_can_be_a_nested_forwarded_output(self):
        root = Block()
        source = Source(value=5.0)
        consumer = root.child("consumer", Scale(gain=3.0))
        branch = root.child("branch", Forward(supplied=Forward(supplied=source)))
        root.connect(branch, "y", consumer, "x")
        root.setup(context())
        view = source.run()
        self.assertIs(branch.y, view)
        self.assertIs(consumer.x, view)
        np.testing.assert_array_equal(consumer.run(), np.full(4, 15.0))

    def test_mixed_outputs_return_cached_tuple_in_declaration_order(self):
        class Parent(Block):
            first: Array = Out(N)
            direct: Array = Out(N)
            last: Array = Out(N)

            def build(self):
                self.source = self.child("source", Source(value=2.0))
                self.connect(self.source, "y", self, "last")
                self.connect(self.source, "y", self, "first")

            def process(self):
                self.source.run()
                self.direct.fill(7)

        parent = Parent()
        parent.setup(context())
        result = parent.run()
        self.assertIs(result[0], parent.first)
        self.assertIs(result[2], parent.last)
        self.assertIs(result[0], result[2])
        self.assertIsNot(result[1], parent.direct)
        self.assertTrue(np.shares_memory(result[1], parent.direct))
        self.assertFalse(result[1].flags.writeable)
        np.testing.assert_array_equal(result[0], np.full(4, 2.0))
        np.testing.assert_array_equal(result[1], np.full(4, 7.0))
        self.assertIs(parent.run(), result)
        parent.reset()
        self.assertIs(parent.run(), result)

    def test_binding_forwarded_output_conflicts_are_atomic_in_both_orders(self):
        buffer = np.zeros(4)
        parent = Boundary()
        source = parent.child("source", Source())
        parent.connect(source, "y", parent, "y")
        records = parent.connections
        with self.assertRaises(StorageError):
            parent.bind_output("y", buffer)
        self.assertIs(parent.connections, records)
        source.bind_output("y", buffer)
        parent.setup(context())
        self.assertIs(source.y, buffer)
        self.assertIs(parent.y, source.run())

        other = Boundary()
        producer = other.child("source", Source())
        other.bind_output("y", buffer)
        records = other.connections
        with self.assertRaises(StorageError):
            other.connect(producer, "y", other, "y")
        self.assertIs(other.connections, records)
        other.setup(context())
        self.assertIs(other.y, buffer)
        self.assertTrue(other.y.flags.writeable)

    def test_sibling_cycle_with_distinct_writers_resolves(self):
        for reverse in (False, True):
            parent = Block()
            a, b = Scale(gain=2.0), Scale(gain=3.0)
            nodes = [("a", a), ("b", b)]
            for name, block in reversed(nodes) if reverse else nodes:
                parent.child(name, block)
            parent.connect(a, "y", b, "x")
            parent.connect(b, "y", a, "x")
            parent.setup(context())
            # Endpoint resolution permits cycles without claiming a valid Schedule.
            self.assertTrue(np.shares_memory(a.x, b.y))
            self.assertTrue(np.shares_memory(b.x, a.y))

    def test_direct_self_alias_is_rejected_by_build_without_poisoning_tree(self):
        parent = Block()
        worker = parent.child("worker", Scale())
        parent.connect(worker, "y", worker, "x")
        connections = parent.connections
        self.assertEqual(len(connections), 1)
        for operation in (parent.build, lambda: parent.setup(context())):
            with self.assertRaisesRegex(WiringError, "own output writer"):
                operation()
            self.assertEqual(parent.describe()["topology"], "open")
            self.assertIs(parent.connections, connections)
            self.assertFalse(parent._tree.failed)
            with self.assertRaisesRegex(SetupError, "requires successful setup"):
                worker.run()

    def test_resolve_forwarded_and_supplied_outputs_to_their_producer(self):
        source = Source()
        inner = Forward(supplied=source)
        outer = Forward(supplied=inner)
        supplied = Source()
        supplied.bind_output("y", np.zeros(4))
        parent = Boundary()
        parent.child("producer", supplied)
        consumer = parent.child("consumer", Scale())
        parent.connect(supplied, "y", consumer, "x")
        parent.connect(supplied, "y", parent, "y")
        owner = Boundary()
        owner.bind_output("y", np.zeros(4))
        for stage in ("recorded", "configured"):
            if stage == "configured":
                for model in (outer, parent, owner):
                    model.setup(context())
            for root, block, port, expected in [
                (outer, outer, "y", (source, "y")),
                (outer, inner, "y", (source, "y")),
                (inner, inner, "y", (source, "y")),
                (outer, source, "y", (source, "y")),
                (parent, parent, "y", (supplied, "y")),
                (parent, consumer, "x", (supplied, "y")),
                (owner, owner, "y", (owner, "y")),
            ]:
                with self.subTest(stage=stage, block=block._identity(), port=port):
                    terminal = resolve_endpoint(root, block, port)
                    self.assertIs(terminal[0], expected[0])
                    self.assertEqual(terminal[1], expected[1])
                    self.assertEqual(terminal[0].schema[terminal[1]].kind, "Out")

    def test_resolve_input_chain_stops_at_the_selected_scope(self):
        root = Boundary()
        branch = root.child("branch", Boundary())
        leaf = branch.child("leaf", Scale())
        sibling = root.child("sibling", Scale())
        branch.connect(branch, "x", leaf, "x")
        branch.connect(leaf, "y", branch, "y")
        root.connect(root, "x", branch, "x")
        root.connect(branch, "y", sibling, "x")
        unwired = branch.child("unwired", Scale())
        for root_scope, block, port, expected in [
            (root, leaf, "x", (root, "x")),
            (root, branch, "x", (root, "x")),
            (root, root, "x", (root, "x")),
            # The parent wired branch.x, but resolution stays within branch.
            (branch, leaf, "x", (branch, "x")),
            (branch, branch, "x", (branch, "x")),
            (leaf, leaf, "x", (leaf, "x")),
            (branch, unwired, "x", (unwired, "x")),
            (root, sibling, "x", (leaf, "y")),
            (root, root, "y", (root, "y")),
        ]:
            with self.subTest(root=root_scope._identity(), block=block._identity(), port=port):
                terminal = resolve_endpoint(root_scope, block, port)
                self.assertIs(terminal[0], expected[0])
                self.assertEqual(terminal[1], expected[1])

    def test_resolve_ddc_port_from_testbench_and_from_ddc_subtree(self):
        tb = DdcTestbench()
        tune = tb.dut.ddc0.tune
        for stage in ("recorded", "configured"):
            if stage == "configured":
                tb.setup(Ctx(rate=ADC_RATE, n=4096, channels=1))
            with self.subTest(stage=stage):
                self.assertEqual(resolve_endpoint(tb, tune, "x"), (tb.stim, "y"))
                self.assertEqual(tb.stim.schema["y"].kind, "Out")
                self.assertEqual(resolve_endpoint(tb.dut, tune, "x"), (tb.dut, "x"))
                self.assertEqual(resolve_endpoint(tb.dut.ddc0, tune, "x"), (tb.dut.ddc0, "x"))
                self.assertEqual(tb.dut.ddc0.schema["x"].kind, "In")
                with self.assertRaisesRegex(WiringError, "assembled output.*resolve_sources"):
                    resolve_endpoint(tb, tb.scope0, "x")
        # Runtime bindings agree with the public query for every input in the tree.
        tb.run()
        for _, block in walk_blocks(tb):
            for name, field in block.schema.items():
                if field.kind == "In":
                    with self.subTest(block=block._identity(), port=name):
                        (record,) = resolve_sources(tb, block, name)
                        terminal, port = record.block, record.port
                        self.assertEqual(terminal.schema[port].kind, "Out")
                        self.assertTrue(np.shares_memory(getattr(block, name), getattr(terminal, port)))

    def test_resolve_rejects_blocks_outside_the_subtree_and_non_ports(self):
        root = Boundary()
        branch = root.child("branch", Boundary())
        leaf = branch.child("leaf", Scale())
        sibling = root.child("sibling", Scale())
        for block in (root, sibling, Scale()):
            with self.subTest(block=block._identity()), self.assertRaisesRegex(WiringError, "outside the selected"):
                resolve_endpoint(branch, block, "x")
        with self.assertRaisesRegex(WiringError, "must be a Block"):
            resolve_endpoint(branch, misuse(object()), "x")
        for port in ("missing", "gain", "leaf"):
            with self.subTest(port=port), self.assertRaisesRegex(WiringError, "does not name an In or Out"):
                resolve_endpoint(root, leaf, port)
        with self.assertRaisesRegex(WiringError, "does not name an In or Out"):
            resolve_endpoint(root, branch, misuse(["x"]))

    def test_resolve_caller_scheduled_feedback_without_following_producer_inputs(self):
        parent = Block()
        a = parent.child("a", Scale())
        b = parent.child("b", Scale())
        parent.connect(a, "y", b, "x")
        parent.connect(b, "y", a, "x")
        self.assertEqual(resolve_endpoint(parent, a, "x"), (b, "y"))
        self.assertEqual(resolve_endpoint(parent, b, "x"), (a, "y"))
        parent.setup(context())
        self.assertEqual(resolve_endpoint(parent, a, "x"), (b, "y"))
        # The recorded self-alias that build later rejects still resolves.
        other = Block()
        worker = other.child("worker", Scale())
        other.connect(worker, "y", worker, "x")
        self.assertEqual(resolve_endpoint(other, worker, "x"), (worker, "y"))
        with self.assertRaisesRegex(WiringError, "own output writer"):
            other.build()

    def test_bound_rows_agree_with_source_query(self):
        class Four(Block):
            y: Array = Out(4, N)

        class Two(Block):
            x: Array = In(2, N)

        root = Block()
        source = root.child("source", Four())
        reader = root.child("reader", Two())
        root.connect(source, "y", reader, "x", channels=slice(1, 3))
        before = resolve_sources(root, reader, "x")
        backing = np.arange(32.0).reshape(4, 8)[:, ::2]
        source.bind_output("y", backing)
        root.setup(context())
        self.assertEqual(before, resolve_sources(root, reader, "x"))
        (record,) = before
        self.assertEqual(
            (record.block, record.port, record.channels, record.source_channels), (source, "y", None, (1, 3))
        )
        self.assertTrue(np.shares_memory(reader.x, backing))
        self.assertFalse(reader.x.flags.writeable)
        source.y += 100
        np.testing.assert_array_equal(reader.x, backing[1:3])

    def test_selection_with_unknown_source_extent_requires_setup(self):
        root = Boundary()
        source = root.child("source", Source())
        root.connect(source, "y", root, "y", channels=slice(0, 4))
        for block, query in [(root, None), (source, slice(1, 2))]:
            with self.assertRaisesRegex(SetupError, "unresolved leading extent"):
                resolve_sources(root, block, "y", channels=query)
        root.setup(context())
        self.assertIsNone(resolve_sources(root, root, "y")[0].source_channels)

    def test_invalid_channel_declarations_are_atomic(self):
        root = Boundary()
        child = root.child("child", Scale())
        for bad in (1, slice(True, 2), slice(-1, 2), slice(2, 2), slice(None, 2), slice(0, None), slice(0, 2, 1)):
            with self.subTest(bad=bad), self.assertRaisesRegex(WiringError, "channel"):
                root.connect(root, "x", child, "x", channels=misuse(bad))
            self.assertEqual(root.connections, ())
        root.connect(root, "x", child, "x", channels=slice(0, 5))
        with self.assertRaisesRegex(ShapeError, "exceeds leading extent"):
            root.setup(context())

    def test_assembly_recording_validates_before_publishing_any_edge(self):
        class Scalar(Block):
            y: Array = Out()

        model = Boundary()
        a, b, c = model.child("a", Source()), model.child("b", Source()), model.child("c", Source())
        scalar = model.child("scalar", Scalar())
        first = (a, "y", slice(0, 2))
        for entries, message in [
            ([], "at least one"),
            ([first, (b, "y", slice(3, 4))], "tile"),
            ([first, (b, "y", slice(1, 4))], "tile"),
            # A symbolic range can fill a gap later, but cannot repair a literal overlap.
            ([first, (b, "y", slice(1, 3)), (c, "y", slice(3 * C, 4 * C))], "must not overlap"),
            ([first, (scalar, "y", slice(2, 3))], "leading axis"),
            ([first, (a, "y", slice(2, 4))], "duplicate"),
            ([first, (Source(), "y", slice(2, 4))], "direct child"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(WiringError, message):
                model.assemble_output("y", misuse(entries))
            self.assertEqual(model.connections, ())
        with self.assertRaisesRegex(WiringError, "scalar source"):
            model.connect(scalar, "y", model, "y", channels=misuse(slice(0, 1)))
        model.assemble_output("y", [(b, "y", slice(2, 4)), first])
        self.assertEqual([e.source_block for e in model.connections], [b, a])
        with self.assertRaisesRegex(WiringError, "already has a source"):
            model.connect(a, "y", model, "y")
        with self.assertRaisesRegex(WiringError, "already has a source"):
            model.assemble_output("y", [first])

    def test_literal_queries_need_proven_extents_through_selections(self):
        class Producer(Block):
            y: Array = Out(5, N)

        class Relay(Block):
            y: Array = Out(C, N)

        for source, known in [(Producer(), True), (Relay(), False)]:
            root = Block()
            relay = root.child("relay", Relay())
            producer = relay.child("producer", source)
            relay.connect(producer, "y", relay, "y", channels=slice(1, 4))
            if known:
                (record,) = resolve_sources(root, relay, "y", channels=slice(1, 2))
                self.assertEqual((record.block, record.source_channels), (source, (2, 3)))
                with self.assertRaisesRegex(
                    WiringError, r"^root/relay \(.*Relay\)\.y: channel range .*exceeds leading extent"
                ):
                    resolve_sources(root, relay, "y", channels=misuse(slice(1, 4)))
            else:
                with self.assertRaisesRegex(SetupError, "unresolved leading extent"):
                    resolve_sources(root, relay, "y", channels=slice(0, 1))

    def test_placements_prove_widths_before_setup_and_setup_still_checks_them(self):
        class Two(Block):
            y: Array = Out(2, N)

        class Rows(Block):
            y: Array = Out(C, N)

        class Bank(Block):
            y: Array = Out(2 * C, N)

        class Four(Block):
            y: Array = Out(4, N)

        class Five(Block):
            y: Array = Out(5, N)

        class Pair(Block):
            x: Array = In(2, N)

        def model(bank_type, leaf_type):
            root = Block()
            bank = root.child("bank", bank_type())
            a, b = bank.child("a", leaf_type()), bank.child("b", leaf_type())
            bank.assemble_output("y", [(a, "y", slice(0, 2)), (b, "y", slice(2, 4))])
            reader = root.child("reader", Pair())
            root.connect(bank, "y", reader, "x", channels=slice(1, 3))
            return root, bank, a, b, reader

        # The tiling proves a symbolic boundary width, and each slot proves a
        # symbolic producer width, for whole and partial queries alike.
        for bank_type, leaf_type in [(Bank, Two), (Four, Rows), (Bank, Rows)]:
            root, bank, a, b, reader = model(bank_type, leaf_type)
            cases = [
                (bank, "y", None, [(a, (0, 2), None), (b, (2, 4), None)]),
                (bank, "y", slice(1, 3), [(a, (1, 2), (1, 2)), (b, (2, 3), (0, 1))]),
                (reader, "x", None, [(a, (0, 1), (1, 2)), (b, (1, 2), (0, 1))]),
            ]
            for configured in (False, True):
                if configured:
                    root.setup(context().replace(channels=2))
                for block, port, query, expected in cases:
                    with self.subTest(
                        case=(bank_type.__name__, leaf_type.__name__), configured=configured, query=query
                    ):
                        records = resolve_sources(root, block, port, channels=query)
                        self.assertEqual([(r.block, r.channels, r.source_channels) for r in records], expected)

            # Setup still rejects a width that differs from the one the placement proved.
            root = model(bank_type, leaf_type)[0]
            with self.assertRaisesRegex(ShapeError, "leading size"):
                root.setup(context())

        root, bank = model(Five, Two)[:2]
        with self.assertRaisesRegex(ShapeError, "assembled width 4 differs from leading extent 5"):
            resolve_sources(root, bank, "y")

    def test_placement_width_is_the_same_on_every_query_path_in_scope(self):
        class Rows(Block):
            y: Array = Out(C, N)

        class Pair(Block):
            a: Array = Out(C, N)
            b: Array = Out(C, N)

        class Four(Block):
            y: Array = Out(4, N)

        class Five(Block):
            y: Array = Out(5, N)

        class One(Block):
            x: Array = In(1, N)

        root = Block()
        bank = root.child("bank", Four())
        a = bank.child("a", Rows())
        relay = bank.child("relay", Rows())
        b = relay.child("b", Rows())
        relay.connect(b, "y", relay, "y")
        bank.assemble_output("y", [(a, "y", slice(0, 2)), (relay, "y", slice(2, 4))])
        sibling = bank.child("sibling", One())
        bank.connect(a, "y", sibling, "x", channels=slice(1, 2))
        outside = root.child("outside", One())
        root.connect(bank, "y", outside, "x", channels=slice(3, 4))

        for stage in ("open", "built", "configured"):
            if stage == "built":
                root.build()
            elif stage == "configured":
                root.setup(context().replace(channels=2))
            if stage != "configured":
                # A placement owned above the selected root is outside the queried topology.
                for scope, block in [(a, a), (relay, b)]:
                    with (
                        self.subTest(scope=scope._identity(), stage=stage),
                        self.assertRaisesRegex(SetupError, "unresolved leading extent"),
                    ):
                        resolve_sources(scope, block, "y", channels=slice(1, 2))
            # A built model reads the placements build traced instead of scanning owners.
            scan = wiring._scan_placements if stage == "open" else AssertionError("scanned a built model")
            with patch.object(wiring, "_scan_placements", side_effect=scan):
                for block, port, query, expected in [
                    (bank, "y", slice(1, 2), (a, (1, 2), (1, 2))),
                    (a, "y", slice(1, 2), (a, (1, 2), (1, 2))),
                    (sibling, "x", None, (a, None, (1, 2))),
                    # Whole forwarding carries the slot width down to the direct producer.
                    (relay, "y", slice(1, 2), (b, (1, 2), (1, 2))),
                    (b, "y", slice(1, 2), (b, (1, 2), (1, 2))),
                    (outside, "x", None, (b, None, (1, 2))),
                ]:
                    with self.subTest(block=block._identity(), stage=stage):
                        (record,) = resolve_sources(root, block, port, channels=query)
                        self.assertEqual((record.block, record.channels, record.source_channels), expected)

        # Before build a producer can be placed twice; conflicting slots prove no width.
        root = Block()
        bank = root.child("bank", Five())
        pair = bank.child("pair", Pair())
        producer = pair.child("producer", Rows())
        pair.connect(producer, "y", pair, "a")
        pair.connect(producer, "y", pair, "b")
        bank.assemble_output("y", [(pair, "a", slice(0, 2)), (pair, "b", slice(2, 5))])
        with self.assertRaisesRegex(SetupError, "unresolved leading extent"):
            resolve_sources(root, producer, "y", channels=slice(0, 1))

    def test_full_coverage_in_each_coordinate_system_before_and_after_setup(self):
        class Four(Block):
            y: Array = Out(4, N)

        class Pair(Block):
            x: Array = In(C, N)

        class Bank(Block):
            y: Array = Out(8, N)

        root = Block()
        bank = root.child("bank", Bank())
        first, last = bank.child("first", Four()), bank.child("last", Four())
        bank.assemble_output("y", [(first, "y", slice(0, 4)), (last, "y", slice(4, 8))])
        reader = root.child("reader", Pair())
        root.connect(bank, "y", reader, "x", channels=slice(5, 7))
        for configured in (False, True):
            if configured:
                root.setup(context().replace(channels=2))
            for block, port, width in [(first, "y", 4), (bank, "y", 8), (reader, "x", 2)]:
                self.assertEqual(
                    resolve_sources(root, block, port, channels=slice(0, width)), resolve_sources(root, block, port)
                )
            for block, port, query, producer, coords, source_coords in [
                (first, "y", None, first, None, None),
                (bank, "y", slice(4, 8), last, (4, 8), None),
                (reader, "x", None, last, None, (1, 3)),
                (reader, "x", slice(0, 1), last, (0, 1), (1, 2)),
            ]:
                (record,) = resolve_sources(root, block, port, channels=query)
                self.assertEqual(
                    (record.block, record.channels, record.source_channels), (producer, coords, source_coords)
                )

    def test_query_rejects_out_of_bounds_recorded_selection_as_shape_error(self):
        class Four(Block):
            y: Array = Out(4)

        model = Boundary()
        leaf = model.child("source", Four())
        model.connect(leaf, "y", model, "y", channels=slice(1, 5))
        with self.assertRaisesRegex(ShapeError, r"root/source .*\.y -> root .*\.y: channel range .*exceeds"):
            resolve_sources(model, model, "y", channels=slice(0, 1))

    def test_symbolic_bounds_reject_param_references_at_recording(self):
        class Counts(Block):
            rows: int = Param(default=2)
            x: Array = In(4)

        root = Counts()
        reader = root.child("reader", Scale())
        with self.assertRaisesRegex(WiringError, "over C and N"):
            root.connect(root, "x", reader, "x", channels=misuse(slice(0, C * Counts.rows)))
        self.assertEqual(root.connections, ())

    def test_assembly_width_and_symbolic_tiling(self):
        for second_start in (C, 3 * C):
            model = Boundary()
            a, b = model.child("a", Source()), model.child("b", Source())
            model.assemble_output("y", [(a, "y", slice(0, 2)), (b, "y", slice(second_start, 4))])
            model.build()
            with self.assertRaisesRegex(SetupError, "tile from zero"):
                model.setup(context())

        class Five(Block):
            y: Array = Out(5)

        model = Five()
        child = model.child("child", Source())
        model.assemble_output("y", [(child, "y", slice(0, 4))])
        with self.assertRaisesRegex(ShapeError, "leading size 5"):
            model.setup(context())

    def test_build_rejects_ranged_forwarding_and_duplicate_placements(self):
        class TwoOut(Block):
            a: Array = Out(4)
            b: Array = Out(4)

        for selection, message in [(slice(0, 4), "whole output"), (None, "placed twice")]:
            model = Boundary()
            relay = model.child("relay", TwoOut())
            child = relay.child("source", Source())
            relay.connect(child, "y", relay, "a", channels=selection)
            relay.connect(child, "y", relay, "b")
            model.assemble_output("y", [(relay, "a", slice(0, 4)), (relay, "b", slice(4, 8))])
            with self.assertRaisesRegex(WiringError, message):
                model.build()
            self.assertEqual(model.describe()["topology"], "open")

    def test_symbolic_selection_uses_recording_owner_and_rejects_inexact_bounds(self):
        class Select(Block):
            x: Array = In(4, N)
            y: Array = Out(C, N)

            def build(self):
                self.worker = self.child("worker", Worker())
                self.connect(self, "x", self.worker, "x", channels=slice(C, 2 * C))
                self.connect(self.worker, "y", self, "y", channels=slice(C, 2 * C))

            def setup(self, ctx):
                self.worker.setup(ctx.replace(channels=1))

        class Worker(Block):
            x: Array = In(2 * C, N)
            y: Array = Out(4 * C, N)

        root = Select()
        root.setup(context().replace(channels=2))
        root.x = np.arange(16.0).reshape(4, 4)
        root.worker.y[...] = root.x
        np.testing.assert_array_equal(root.worker.x, root.x[2:])
        np.testing.assert_array_equal(root.y, root.x[2:])

        for bad, message in [(slice(0, C / 2), "non-negative integer"), (slice(C, C), "nonempty")]:
            model = Boundary()
            leaf = model.child("leaf", Scale())
            model.connect(model, "x", leaf, "x", channels=bad)
            with self.assertRaisesRegex(SetupError, "root.*" + message):
                model.setup(context())

    def test_selection_composes_across_ranged_output_forwarding(self):
        class Relay(Block):
            y: Array = Out(3, N)

        class Producer(Block):
            y: Array = Out(5, N)

        class Reader(Block):
            x: Array = In(1, N)

        root = Block()
        relay = root.child("relay", Relay())
        writer = relay.child("writer", Producer())
        reader = root.child("reader", Reader())
        relay.connect(writer, "y", relay, "y", channels=slice(2, 5))
        root.connect(relay, "y", reader, "x", channels=slice(1, 2))
        (record,) = resolve_sources(root, reader, "x")
        self.assertEqual((record.block, record.source_channels), (writer, (3, 4)))
        backing = np.arange(20.0).reshape(4, 5).T[::-1]
        writer.bind_output("y", backing)
        root.setup(context())
        self.assertTrue(np.shares_memory(reader.x, backing))
        self.assertFalse(relay.y.flags.writeable)
        np.testing.assert_array_equal(reader.x, backing[3:4])
