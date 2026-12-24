"""9C fault injection on temporary 4A databases. Never imports the Firebase SDK."""
from copy import deepcopy
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace

from agv_system.console import Console
from agv_system.console.runtime import HistoryWorker
from agv_system.panel.ko import sync_text
from agv_system.storage import RPiStore
from agv_system.storage.firestore import FirestoreHistory
from agv_system.storage.sync import CAPACITY, TIMEOUT, CloudSync
from agv_system.storage.test_storage import SpoolCase


class PermissionDenied(Exception):
    pass


class ResourceExhausted(Exception):
    pass


class AlreadyExists(Exception):
    pass


class Collection:
    def __init__(self):
        self.saved = {}
        self.writes = 0
        self.fail = self.lose = self.race = None
        self.hold, self.entered = Event(), Event()
        self.hold.set()

    def document(self, key):
        def get(retry, timeout):
            assert retry is None and 0 < timeout <= 5
            self.entered.set()
            self.hold.wait(3)
            if self.fail:
                raise self.fail()
            return SimpleNamespace(exists=key in self.saved,
                                   to_dict=lambda: deepcopy(self.saved[key]))

        def create(data, retry, timeout):
            assert retry is None and data["item_id"] == key
            if self.race:
                self.saved[key] = dict(data, run_id="different")
            if key in self.saved:
                raise AlreadyExists()
            self.saved[key] = deepcopy(data)
            self.writes += 1
            if self.lose:
                raise TimeoutError()

        return SimpleNamespace(get=get, create=create)


class SyncTests(SpoolCase):
    def setUp(self):
        super().setUp()
        self.docs = Collection()
        self.cloud = FirestoreHistory(self.docs, 123)
        self.record("RUN_OPENED")
        self.sent = self.sync()
        self.key = self.sent["items"][0]["item_id"]

    def start(self):
        sync = CloudSync(lambda: self.cloud, clock=lambda: self.now)
        done = Event()
        worker = Thread(target=sync.run, args=(done,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 2)
        self.addCleanup(done.set)
        self.addCleanup(self.docs.hold.set)
        return sync

    def finish(self, sync):
        sync.tick(self.rpi)
        deadline = monotonic() + 2
        while sync.current is not None and monotonic() < deadline:
            sleep(.005)
            sync.tick(self.rpi)
        self.assertIsNone(sync.current)

    def test_lost_response_restart_and_duplicate(self):
        self.docs.lose = True
        self.finish(self.start())
        self.assertEqual(self.rpi.stats()["warnings"], {"OFFLINE": 1})
        self.rpi.maintain()
        self.assertEqual(self.rpi.stats()["pending_count"], 1)
        self.reboot_rpi()
        self.now += 2
        self.finish(self.start())
        self.assertEqual(self.rpi.stats()["pending_count"], 0)
        self.assertEqual(self.docs.writes, 1)
        self.assertEqual(self.docs.saved[self.key]["kind"], "RUN_OPENED")

    def test_offline_auth_quota_restart(self):
        for error, reason in ((ConnectionError, "OFFLINE"), (PermissionDenied, "AUTH"),
                              (ResourceExhausted, "QUOTA")):
            self.docs.fail = error
            self.finish(self.start())
            self.rpi.maintain()
            self.reboot_rpi()
            self.assertEqual(self.rpi.stats()["warnings"], {reason: 1})
            self.assertEqual(self.rpi.stats()["pending_count"], 1)
            self.assertIsNone(self.rpi.next_upload())
            self.now += 8
        self.docs.fail = None
        self.finish(self.start())
        self.assertEqual(self.rpi.stats()["pending_count"], 0)

    def test_same_key_divergence_and_create_race(self):
        self.docs.race = True
        self.finish(self.start())
        self.assertEqual(self.rpi.stats()["warnings"], {"ID_CONFLICT": 1})
        self.now += 5
        self.docs.saved[self.key]["run_id"] = "A"
        self.docs.saved[self.key]["payload"]["reason"] = "OTHER"
        self.finish(self.start())
        self.assertEqual(self.rpi.stats()["warnings"], {"ID_CONFLICT": 1})
        self.assertEqual(self.docs.writes, 0)

    def test_attachment_is_held_without_blocking_the_end_of_a_run(self):
        key = self.agv.attach("A", 12, b"synthetic")
        self.record("RUN_ENDED")
        batch = self.agv.next_batch()
        receipt = self.rpi.receive(batch, files={key: self.agv.attachment(key)})
        self.assertEqual(receipt["retry_ids"], [])
        self.finish(self.start())
        self.rpi.maintain()
        self.assertEqual(self.rpi.attachment(key), b"synthetic")
        self.assertEqual(self.rpi.stats()["warnings"], {"ATTACHMENT_HELD": 1})
        self.assertEqual({row["kind"] for row in self.docs.saved.values()},
                         {"RUN_OPENED", "RUN_ENDED"})
        self.assertNotIn(key, self.docs.saved)

    def test_compressed_receipt_after_reboot_needs_cloud_evidence(self):
        self.record("RUN_ENDED")
        self.sync()
        self.finish(self.start())
        self.rpi.maintain()
        self.assertEqual(self.rpi.progress("A")["prefix"], 2)
        self.reboot_rpi()
        sync = self.start()
        self.assertEqual(self.rpi.receive(self.sent, remote=sync)["stored_ids"], [])
        self.finish(sync)
        self.assertEqual(self.rpi.receive(self.sent, remote=sync)["stored_ids"], [self.key])
        altered = deepcopy(self.sent)
        altered["items"][0]["payload"]["reason"] = "OTHER"
        self.assertEqual(self.rpi.receive(altered, remote=sync)["stored_ids"], [])
        self.now += 200
        self.assertIsNone(sync.lookup(self.key))
        for i in range(CAPACITY * 2):
            sync.lookup(str(i))
        self.assertEqual(len(sync.probes), CAPACITY)

    def test_overdue_request_never_confirms_late_response(self):
        self.docs.hold.clear()
        sync = self.start()
        sync.tick(self.rpi)
        self.assertTrue(self.docs.entered.wait(1))
        self.now += TIMEOUT + 1
        sync.tick(self.rpi)
        self.assertEqual(self.rpi.stats()["warnings"], {"OFFLINE": 1})
        self.docs.hold.set()
        self.finish(sync)
        self.assertEqual(self.rpi.stats()["pending_count"], 1)
        self.now += 2
        self.finish(sync)
        self.assertEqual(self.docs.writes, 1)
        self.assertEqual(self.rpi.stats()["pending_count"], 0)

    def test_receive_while_offline_and_resume_without_agv(self):
        self.docs.hold.clear()
        sync = self.start()
        self.rpi.close()
        done = Event()
        console = Console()
        history = HistoryWorker(console, self.root / "r", done, sync=sync)
        worker = Thread(target=history.run, daemon=True)
        worker.start()
        try:
            self.assertTrue(self.docs.entered.wait(2))
            self.record("RUN_ENDED")
            batch = self.agv.next_batch()
            history.work.put_nowait(batch)
            _, ids = history.done.get(timeout=1)
            self.assertEqual(ids, [batch["items"][0]["item_id"]])
            self.docs.hold.set()
            deadline = monotonic() + 3
            while monotonic() < deadline:
                with console.lock:
                    if console.store and console.store[2]["pending_count"] == 0:
                        self.assertIn("동기화 완료", sync_text({"rpi": console.store[2]}))
                        break
                sleep(.01)
            else:
                self.fail("no cloud confirmation")
        finally:
            done.set()
            worker.join(2)
        with RPiStore(self.root / "r") as store:
            self.assertEqual(store.stats()["pending_count"], 0)
            self.assertEqual(self.docs.writes, 2)
