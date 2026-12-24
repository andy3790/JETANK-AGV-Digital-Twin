"""Direct 6B record and 3A receipt compatibility checks."""

from types import SimpleNamespace
import unittest

from agv_system.console import DestinationRequest
from agv_system.console.demo import DemoStorage
from agv_system.dispatch import Dispatch, MockCapabilities, Panel, Simulation
from agv_system.dispatch.__main__ import exchange
from agv_system.navigation import Fix, Passage, RoadGraph, Run, Visit
from agv_system.safety import SegmentBlocked
from agv_system.safety.trials import Trial


class Contracts(unittest.TestCase):
    def test_segment_blocked_from_safety_drive(self):
        trial = Trial()
        s = trial.s
        graph = RoadGraph("E", "v1", "double")
        run = Run("E", "v1", "A", "B")
        graph.begin(run)
        graph.observe(run, Visit(visit_id="1", node_id="X", match_ref="x", frame_id=1,
                                 capture_ms=10, kind="marker", confidence=.9))
        graph.observe(run, Visit(visit_id="2", node_id="Y", match_ref="y", frame_id=2,
                                 capture_ms=20, kind="stop", confidence=.9,
                                 area_id="orange", stop_id="Y"),
                      Passage(segment_id="X-Y", from_visit="1", confidence=.9, direction="forward",
                              entry="main", exit="main", traversal_ref="trip", arrival_ref="arrival"))
        d = Dispatch(graph, run, MockCapabilities(move_to_area=True, max_pwm=.2))
        req = DestinationRequest("id", "Y", "B", "C", "S", "A", "E", "v1", s.state_rev, s.drive_epoch)
        fix = Fix(run=run, node_id="X", direction="forward", approach="main", frame_id=3,
                  capture_ms=100, confirmed=True)
        d.preview(req, s, fix, trial.t)
        d.approve(req, s, fix, trial.t)
        d.queue_start(req, s, fix, trial.t, lambda: "start")
        body = dict(op="START_AUTO", command_id="start", mission_id="M", task="FOLLOW_LINE",
                    loss_policy="STOP", max_pwm=.2, boot_id="B", connection_id="C", session_id="S",
                    expected_rev=s.state_rev, run_id="A", tick_id=trial.tick)
        d.bind_start(body)
        d.prepare(body.copy(), s, fix, trial.t)
        trial.active()
        trial.step(trial.t + 25, trial.sample(state="blocked"))
        event, = (r for r in trial.r.records if isinstance(r, SegmentBlocked))
        self.assertTrue(d.accept_block(event, trial.t))
        self.assertFalse(d.accept_block(event, trial.t))
        self.assertTrue(graph.snapshot()["segments"][0]["blocked"])
        self.assertEqual(d.phase, "STOPPING")
        self.assertIsNone(d.outcome)
        trial.reply()
        self.assertEqual(trial.s.motor_output, "ZERO_CONFIRMED")

    def test_overlapping_batches_and_duplicate_receipt(self):
        sim = Simulation(Panel(clock=lambda: 0), "B")
        self.addCleanup(sim.close)
        storage = DemoStorage(None, "B", None)
        worker = SimpleNamespace(inbox=lambda: [])
        history = sim.panel.control.history
        for i in ("first", "second"):
            item = dict(item_id=i, seq=1, kind="test", occurred_at=0, payload={})
            storage.batches.put(dict(device_id="AGV_01", run_id="R", batch_id=i, items=[item]))
            exchange(sim, worker, storage)
            self.assertEqual(history.take()["batch_id"], i)
        for i in ("second", "first"):
            history.confirmed(i, "R", [i])
            packet, = history.outgoing()
            sim.edge.receive(packet)
            exchange(sim, worker, storage)
            self.assertEqual(storage.receipts.get_nowait()["stored_ids"], [i])
        sim.edge.receive(packet)
        exchange(sim, worker, storage)
        self.assertEqual(sim.edge.drops["BAD_RECEIPT"], 1)
        self.assertTrue(storage.receipts.empty())
