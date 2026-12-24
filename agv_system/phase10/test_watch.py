"""Replay the storage edge cases without PySide, hardware or broker access."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from agv_system.storage._database import _SCHEMA
from .watch import boundary, reader


class WatchTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = sqlite3.connect(self.root / "spool.sqlite", isolation_level=None)
        self.addCleanup(self.db.close)
        self.db.executescript(_SCHEMA)
        self.db.execute("""INSERT INTO runs(run_id,environment_id,high,final_seq,outcome)
                           VALUES('run','mat',3,3,'RUN_ENDED')""")
        self.watch = reader(self.root)
        self.addCleanup(self.watch.close)

    def add(self, *numbers):
        for n in numbers:
            self.db.execute("""INSERT INTO items(item_id,run_id,seq,digest,size,created)
                               VALUES(?,'run',?,'x',0,0)""", (str(n), n))
            self.db.execute("INSERT INTO outbox(item_id,confirmed) VALUES(?,1)", (str(n),))

    def status(self):
        return boundary(self.watch, "run")

    def test_read_only_unknown_and_pending(self):
        with self.assertRaises(sqlite3.OperationalError):
            self.watch.execute("UPDATE runs SET high=0")
        self.assertIsNone(boundary(self.watch, "other"))
        self.add(1, 2, 3)
        self.db.execute("UPDATE outbox SET confirmed=NULL WHERE item_id='2'")
        self.assertTrue(self.status()["saved"])
        self.assertFalse(self.status()["confirmed"])
        self.db.execute("UPDATE outbox SET confirmed=2")
        self.assertTrue(self.status()["confirmed"])

    def test_late_missing_and_extra(self):
        self.add(1, 3)
        self.assertFalse(self.status()["saved"])
        self.add(4)
        self.assertFalse(self.status()["saved"])
        self.db.execute("DELETE FROM items WHERE seq=4")
        self.add(2)
        self.assertTrue(self.status()["confirmed"])

    def test_compacted_prefix_and_omissions(self):
        self.db.execute("UPDATE runs SET prefix=2")
        self.add(3)
        self.assertTrue(self.status()["confirmed"])
        self.db.execute("DELETE FROM items")
        self.assertFalse(self.status()["confirmed"])
        self.db.execute("UPDATE runs SET prefix=3")
        self.assertTrue(self.status()["confirmed"])
        self.db.execute("UPDATE runs SET omissions=1")
        self.assertFalse(self.status()["saved"])

    def test_unclosed_or_wrong_boundary(self):
        self.add(1, 2, 3)
        self.db.execute("UPDATE runs SET final_seq=NULL")
        self.assertFalse(self.status()["confirmed"])
        self.db.execute("UPDATE runs SET final_seq=3,high=2")
        self.assertFalse(self.status()["confirmed"])
        self.db.execute("UPDATE runs SET high=3,outcome=NULL")
        self.assertFalse(self.status()["confirmed"])
        self.db.execute("UPDATE runs SET outcome='INTERRUPTED'")
        self.assertEqual(self.status()["outcome"], "INTERRUPTED")
        self.assertTrue(self.status()["confirmed"])
