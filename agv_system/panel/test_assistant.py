import json
from pathlib import Path
import tempfile
import unittest

from . import assistant as a


class ReadOnly(unittest.TestCase):
    def setUp(self):
        self.packet = dict(phase="arrived",zero=True,live=True,reason="finish",
                           spec=dict(goal="red",origin="green"),destination="blue",change="direct",
                           token="private",owner="private",session="private",run="private")

    def test_result_excludes_control(self):
        r = a.snapshot(self.packet)
        self.assertNotIn("private",json.dumps(r))
        self.assertIsNone(a.snapshot(dict(self.packet,phase="driving")))
        self.assertEqual((r["goal"],r["previous"]),("blue","red"))
        self.assertIn("최종 목표 파랑",a.facts(r))
        for text in a.request("summary","",r,[])["choices"]:
            self.assertIn("파랑 구역 도착",text)
            self.assertNotIn("빨강 구역 도착",text)
        self.assertIn("출력 0 미확인",a.facts(dict(r,zero=False)))
        self.assertNotIn("도착 확인",a.facts(dict(r,zero=False)))
        self.assertFalse(any("도착" in v for v in a.phrasing(dict(r,zero=False),"summary")))
        with self.assertRaises(ValueError):
            a.request("error","",r,[])

    def test_ask_does_not_receive_private_data(self):
        req = a.request("ask","안녕",a.snapshot(self.packet),a.PADS)
        self.assertEqual(req,dict(kind="ask",text="안녕"))
        for text in ("","  ","A"*121,"<|im_start|>"):
            with self.assertRaises(ValueError):
                a.request("ask",text,None,[])

    def test_reject_ambiguous_unreachable(self):
        for text in ("거기","노랑 아니고 파랑","파란 곳에 가지 마","초록","파랑 제외","파랑 정지"):
            with self.assertRaises(ValueError):
                a.request("goal",text,None,["blue"])
        for text in ("파란 창고에 가줘","파랑","blue"):
            self.assertEqual(a.requested(text,["blue"]),"blue")
        for k in a.PADS:
            self.assertEqual(a.requested(a.LABELS[k]+"으로",a.PADS),k)
        self.assertEqual(a.requested("주황색 창고로 이동",a.PADS),"orange")

    def test_last_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"last.json"
            self.assertIsNone(a.load_last(path))
            a.save_last(a.snapshot(self.packet),path)
            error = a.snapshot(dict(self.packet,phase="stopped",reason="link"))
            a.save_last(error,path)
            self.assertEqual(a.load_last(path),error)
            self.assertEqual(list(path.parent.iterdir()),[path])
            self.assertIn("무선",a.request("error","",error,[])["text"])
            path.write_text('{"command":"start"}')
            self.assertIsNone(a.load_last(path))
            path.write_text("!"*1500)
            self.assertIsNone(a.load_last(path))
