"""7C side of the callback contract, using real Panel and Simulation, no PC."""

from unittest.mock import patch

from agv_system.dispatch.test_dispatch import PanelCase
from agv_system.navigation import BlockEvent, Rejected


class TwinContract(PanelCase):
    def intent(self, stop="stop-K"):
        state = self.read()["state"]
        fields = ("boot_id", "connection_id", "environment_id", "map_version", "run_id",
                  "state_rev", "drive_epoch", "state", "mission_id")
        return dict(destination_id=stop, revision=self.sim.graph.snapshot()["revision"],
                    **{k: state[k] for k in fields})

    def test_explicit_suggestion_only_then_local_approval_and_start(self):
        intent = self.intent()
        with patch.object(self.panel, "request_destination", wraps=self.panel.request_destination) as hook:
            # Reading the preview data is not an explicit PC request.
            self.tick(4)
            hook.assert_not_called()
            self.assertIsNone(self.read()["suggestion"])
            self.assertIs(self.panel.request_from_twin(intent), True)
            self.assertIs(self.panel.request_from_twin(dict(intent)), False)
            hook.assert_called_once_with(self.d.run, "stop-K")
            self.tick(12)
            self.assertEqual(self.read()["suggestion"], "stop-K")
            self.assertEqual(self.d.phase, "IDLE")
            self.assertIsNone(self.d.route)
            self.assertFalse(self.sim.audit.approvals)
            self.assertFalse(self.sim.audit.missions)
            self.assertEqual(self.sim.audit.nonzero, 0)
        self.post("DESTINATION", "stop-K")
        self.assertIs(self.panel.request_from_twin(self.intent("stop-B")), False)
        self.post("APPROVE", "stop-K")
        self.tick(12)
        self.assertFalse(self.sim.audit.missions)
        self.assertEqual(self.sim.audit.nonzero, 0)
        self.post("START", "stop-K")
        self.tick(12)
        self.assertIs(self.panel.request_from_twin(self.intent("stop-B")), False)
        self.tick(110)
        self.assertEqual(self.d.phase, "ARRIVED")
        self.assertEqual(self.d.plan.stop_id, "stop-K")

    def test_invalid_inputs_leave_prior_suggestion_unchanged(self):
        self.assertIs(self.panel.request_from_twin(self.intent()), True)
        intent = self.intent("stop-B")
        cases = [None, [], {}, dict(intent, session_id="x"), dict(intent, destination_id="unknown"),
                 dict(intent, drive_epoch=True), dict(intent, revision=float(intent["revision"]))]
        for key, value in intent.items():
            cases.append({k: v for k, v in intent.items() if k != key})
            cases.append(dict(intent, **{key: value - 1 if type(value) is int else "wrong"}))
        for case in cases:
            with self.subTest(intent=case):
                self.assertIs(self.panel.request_from_twin(case), False)
                self.assertEqual(self.read()["suggestion"], "stop-K")
        for result in ({"destination": "stop-B", "approved": True}, None,
                       {"destination": "stop-K", "approved": False}, Rejected("BUSY")):
            with patch.object(self.panel, "request_destination", side_effect=[result]):
                self.assertIs(self.panel.request_from_twin(intent), False)
                self.assertEqual(self.read()["suggestion"], "stop-K")
        self.sim.graph.block(BlockEvent(self.d.run, "JB", 1, True))
        self.assertIs(self.panel.request_from_twin(intent), False)
        self.assertEqual(self.read()["suggestion"], "stop-K")
        self.assertEqual(self.sim.audit.nonzero, 0)

    def test_disconnect_and_reconnect_do_not_replay(self):
        intent = self.intent()
        self.assertIs(self.panel.request_from_twin(intent), True)
        with patch.object(self.panel, "request_destination", wraps=self.panel.request_destination) as hook:
            self.sim.disconnect()
            self.assertIs(self.panel.request_from_twin(dict(intent, destination_id="stop-B")), False)
            self.sim.connect()
            self.tick(10)
            self.post("CLAIM")
            self.tick(10)
            self.post("RESET")
            self.tick(6)
            self.ready()
            self.assertIsNone(self.read()["suggestion"])
            self.assertIs(self.panel.request_from_twin(intent), False)
            hook.assert_not_called()
            self.assertFalse(self.sim.audit.missions)
            self.assertEqual(self.sim.audit.nonzero, 0)

    def test_unavailable_console_rejects_without_replacing_suggestion(self):
        self.assertIs(self.panel.request_from_twin(self.intent()), True)
        intent = self.intent("stop-B")
        with patch.object(self.panel, "destination", None):
            self.assertIs(self.panel.request_from_twin(intent), False)
        self.panel.storage_status(self.panel.storage_context(), None, error="offline")
        self.assertIs(self.panel.request_from_twin(intent), False)
        self.assertEqual(self.read()["suggestion"], "stop-K")
        self.assertEqual(self.d.phase, "IDLE")
        self.assertFalse(self.sim.audit.missions)
        self.assertEqual(self.sim.audit.nonzero, 0)
