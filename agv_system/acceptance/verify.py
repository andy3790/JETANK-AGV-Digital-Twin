"""Independent checks on a complete acceptance run's evidence files."""
import argparse
import json
from pathlib import Path
import unittest

from .__main__ import CASES, local, report, validate_registry
from .cases import GUI_CLOSE, GUI_SILENT


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(name):
            return json.loads((cls.root / name).read_text(encoding="utf-8"))
        cls.index = read("index.json")
        cls.rows = {key: read(key+".json") for key in CASES}

    def test_complete(self):
        self.assertTrue(self.index["full"])
        self.assertEqual(self.index["blocked"], [])
        validate_registry(self.rows)
        self.assertCountEqual([entry["id"] for entry in self.index["rows"]], list(self.rows))
        self.assertEqual({k[:2] for k in self.rows}, {f"{i:02}" for i in range(1,23)})
        self.assertEqual(len(self.index["rows"]), len(self.rows))
        for entry in self.index["rows"]:
            key = entry["id"]
            row = self.rows[key]
            self.assertEqual(entry, {k:v for k,v in row.items() if k!="trace"})
            self.assertEqual(entry["expected"], CASES[key][0])
            self.assertTrue(row["trace"])
            self.assertFalse(row["blocking"])
            self.assertEqual(row["status"], "통과")
        self.assertEqual((self.root/"RESULTS.md").read_text(encoding="utf-8"),
                         report([self.rows[k] for k in sorted(self.rows)]))

    def test_no_stale_output(self):
        for key,row in self.rows.items():
            for c in row["trace"]:
                self.assertIsNone(c.get("physical_stop_ms"))
                self.assertEqual(c.get("physical","UNKNOWN"),"UNKNOWN")
                for o in c.get("writes",[]):
                    if not any(o["pwm"]):
                        continue
                    with self.subTest(key=key,t=c["agv_ms"]):
                        p = o["permit"]
                        self.assertFalse(c["inhibits"])
                        self.assertIsNone(c["stop"])
                        self.assertLess(o["ms"],o["until_ms"])
                        self.assertLessEqual(o["until_ms"],min(p["expires_ms"],o["ms"]+180))
                        self.assertEqual((c["boot"],c["epoch"],c["run"],c["mission"],c["state"]),
                                         (p["boot_id"],p["drive_epoch"],p["run_id"],
                                          p["mission_id"],p["state"]))

    def test_stop_barrier(self):
        for key in (GUI_CLOSE,GUI_SILENT,"08-Wi-Fi","08-server","08-broker","10","11","12","20"):
            with self.subTest(key=key):
                trace = self.rows[key]["trace"]
                fault = next(i for i,e in enumerate(trace) if "cause" in e)
                at = trace[fault]["injected_agv_ms"]
                # 10 already has a pending SET_MODE stop in the same millisecond.
                stop = next(c for c in trace if c.get("stop") and c["agv_ms"] >= at)
                if key=="10":
                    self.assertEqual(stop["agv_ms"],at)
                    self.assertTrue(any(a["result"]=="ABORTED" for c in trace[fault:]
                                        for a in c.get("acks",[])))
                detected = stop["detected_ms"]
                self.assertLessEqual(at,detected)
                self.assertLessEqual(detected,at+500)
                self.assertIn(detected,stop["zero_write_ms"])
                if key=="11":
                    self.assertEqual(stop["api_return_ms"],[])
                    self.assertTrue(any(c.get("state")=="FAULT" and c["agv_ms"]==detected+300
                                        for c in trace[fault:]))
                else:
                    self.assertIn(detected,stop["api_return_ms"])

    def test_gui_paths(self):
        for key in (GUI_CLOSE, GUI_SILENT):
            with self.subTest(key=key):
                self.check_gui(self.rows[key]["trace"], key == GUI_CLOSE)

    def check_gui(self, trace, close):
        """Reconstruct the sequence from the wire and motor events, not the verdict."""
        fault, = [i for i,e in enumerate(trace) if "cause" in e]
        trigger = trace[fault]
        t = trigger["injected_agv_ms"]
        self.assertEqual(trigger["cause"], "CLOSE" if close else "GUI_SILENT")
        active = next(c for c in reversed(trace[:fault]) if "agv_ms" in c)
        self.assertEqual((active["state"], active["authority"], active["loss_policy"]),
                         ("AUTO_ACTIVE", "REMOTE", "STOP"))
        self.assertTrue(trigger["owner"] and active["mission"] and any(trigger["pwm"]))
        self.assertEqual(active["mission"], trigger["mission"])
        self.assertTrue(any(o["pwm"] == trigger["pwm"] and o["ms"] <= t < o["until_ms"]
                            for o in active["writes"]))
        echo = next(e for e in reversed(trace[:fault]) if e.get("downlink") == "link/echo")
        self.assertTrue(echo["received"])
        self.assertEqual(echo["payload"]["session_id"], active["session"])
        issued, = [c["agv_ms"] for c in trace[:fault] if c.get("tick") == echo["payload"]["tick_id"]]
        self.assertEqual(trigger["last_echo_ms"], issued)
        self.assertEqual(trigger["deadline_ms"], issued + 500)

        tail = trace[fault+1:]
        retired, new, recovered = [e for e in tail if "screen_event" in e]
        self.assertEqual([e["screen_event"] for e in (retired,new,recovered)],
                         ["closed" if close else "expired", "new", "reconnected"])
        self.assertFalse(any(e["owner"] for e in (retired,new,recovered)))
        self.assertNotEqual(new["screen"], trigger["screen"])
        self.assertEqual((recovered["screen"], recovered["enabled"], recovered["restarts"],
                          recovered["nonzero"]), (new["screen"], False, 0, 0))
        self.assertEqual([e["gui_request"] for e in tail if e.get("screen") == trigger["screen"]
                          and "gui_request" in e], ["CLOSE"] if close else [])
        self.assertFalse(any(e.get("downlink") == "link/echo" for e in tail))
        self.assertTrue(any(e.get("gui_request") == "DISPLAY" and e["screen"] == new["screen"]
                            for e in tail))
        cycles = [c for c in tail if "agv_ms" in c]
        i = next(i for i,c in enumerate(cycles) if c["stop"])
        stop, reply = cycles[i:i+2]
        at = stop["detected_ms"]
        self.assertEqual(at, stop["agv_ms"])
        self.assertLessEqual(at, issued + 500)
        self.assertGreater(stop["epoch"], active["epoch"])
        self.assertTrue(any(o["stop_id"] == stop["stop"]["stop_id"] and o["ms"] == at
                            and not any(o["pwm"]) for o in stop["writes"]))
        self.assertEqual((reply["agv_ms"], reply["epoch"], reply["stop"], reply["output"]),
                         (at, stop["epoch"], None, "ZERO_CONFIRMED"))
        for c in cycles[i:]:
            self.assertIsNone(c["permit"])
            self.assertIsNone(c["mission"])
            self.assertFalse(any(any(o["pwm"]) for o in c["writes"]))
            self.assertFalse(any(kind in ("ACQUIRING","RUNNING") for kind,_ in c["events"]))
        lost = next(c for c in cycles if c["state"] == "LINK_LOST")
        self.assertLessEqual(lost["agv_ms"], issued + 500)
        self.assertIsNone(lost["session"])
        self.assertEqual(lost["connection"],active["connection"])
        self.assertNotEqual(cycles[-1]["connection"],active["connection"])
        self.assertTrue(all(not c["session"] for c in cycles[cycles.index(lost):]))
        if close:
            self.assertTrue(retired["old_request_rejected"])
            self.assertEqual(retired["at_ms"], t)
            self.assertEqual(tail[0]["gui_request"], "CLOSE")
            packet, = [e for e in tail if e.get("downlink") == "cmd/stop"]
            self.assertLess(tail.index(packet), tail.index(stop))
            self.assertTrue(packet["received"])
            self.assertEqual(packet["queued_agv_ms"], t)
            cmd = packet["payload"]
            self.assertEqual((cmd["op"],cmd["reason"]), ("STOP","GUI_CLOSED"))
            self.assertEqual((i,at), (0,t+50))
            self.assertIn(["CANCELLED","GUI_CLOSED"], stop["events"])
            self.assertIn(["STOPPING","GUI_CLOSED"], stop["events"])
            for cycle,result in ((stop,"ACCEPTED"), (reply,"APPLIED")):
                self.assertTrue(any(a["command_id"] == cmd["command_id"] and a["result"] == result
                                    for a in cycle["acks"]))
            self.assertEqual(reply["state"], "STANDBY")
            self.assertLess(at, lost["agv_ms"])
        else:
            self.assertLessEqual(retired["at_ms"], issued + 500)
            self.assertFalse(any(e.get("payload",{}).get("reason") == "GUI_CLOSED" for e in tail))
            self.assertIn(["STOPPING","ECHO_TIMEOUT"], stop["events"])
            self.assertIn(["ABORTED","ECHO_TIMEOUT"], stop["events"])
            self.assertIsNone(stop["session"])

    def test_receipt_trials(self):
        for name in ("demo-new","demo-same","direct-new","direct-same"):
            row = self.rows["19-"+name]
            trials = row["trace"]
            self.assertEqual(len(trials),7)
            self.assertEqual(len({x["item_id"] for x in trials}),7)
            self.assertEqual(row["status"], "통과")
            previous = None
            for i,r in enumerate(trials):
                with self.subTest(path=name, repeat=i):
                    self.assertEqual(len(r["batch_ids"]),20)
                    self.assertEqual(len(set(r["batch_ids"])),20 if name.endswith("new") else 1)
                    self.assertEqual(r["accepted_attempt"],20)
                    if i<6:
                        self.assertEqual(r["dropped"],19)
                    if i:
                        self.assertEqual(r["start"],previous)
                        self.assertGreater(r["transport_bytes"],0)
                        self.assertEqual(r["delayed_copies"],2)
                    self.assertEqual(r["incorrect_confirmations"]+r["duplicates"]+
                                     r["unconfirmed_deletions"],0)
                    self.assertEqual(r["old_to_sqlite"], 0)
                    self.assertEqual(r["curve"], [1] * 20)
                    self.assertEqual(r["peak"]["AGV_pending"], 1)
                    for field in r["peak"]:
                        self.assertEqual(r["start"][field],0)
                        self.assertEqual(r["after"][field],0)
                        self.assertLessEqual(r["peak"][field],1)
                    previous = r["after"]
            if name.endswith("new"):
                self.assertTrue(trials[-1]["same_item_delay"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    Evidence.root = parser.parse_args().root
    local.register()
    unittest.main(argv=["verify"],verbosity=2)
