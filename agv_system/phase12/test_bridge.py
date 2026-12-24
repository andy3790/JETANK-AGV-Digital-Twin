import json
from http.client import HTTPConnection
import unittest

from .bridge import Offers,serve,options,OBS
from .course import checked,plan
from .mat import edges, ROADS


class TestProposals(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        self.store = Offers(lambda:self.now)
        self.store.update('run',dict(phase='ready'),options(()))
        self.msg = dict(offer=self.store.snapshot()['offer'],goal='blue')

    def test_replay_and_authority(self):
        for bad in (None,{},dict(self.msg,op='start'),dict(self.msg,cruise=1.),
                    dict(self.msg,goal='outer'),dict(self.msg,goal=[])):
            self.assertFalse(self.store.submit(bad))
        self.assertTrue(self.store.submit(self.msg))
        self.assertFalse(self.store.submit(self.msg))
        self.assertFalse(self.store.take('blue','other'))
        self.assertTrue(self.store.take('blue','run'))
        self.assertFalse(self.store.take('blue','run'))

    def test_expiry_reconnect_and_scope(self):
        self.now += 1
        self.assertFalse(self.store.submit(self.msg))
        self.store.update('run',{},['blue'])
        self.msg.update(offer=self.store.snapshot()['offer'])
        self.assertTrue(self.store.submit(self.msg))
        self.store.update('next',{},['blue'])
        self.assertIsNone(self.store.snapshot()['pending'])
        self.assertFalse(self.store.submit(self.msg))
        self.msg.update(offer=self.store.snapshot()['offer'])
        self.assertTrue(self.store.submit(self.msg))
        for _ in range(31):
            self.now += .5
            self.store.update('next',{},['blue'])
        self.assertFalse(self.store.take('blue','next'))

    def test_session_pause(self):
        self.assertTrue(self.store.submit(self.msg))
        self.store.update('run',{},[])
        self.assertFalse(self.store.take('blue','run'))
        self.assertFalse(self.store.submit(self.msg))

    def test_observed_detour(self):
        self.assertEqual(set(ROADS),set(OBS['segments']))
        self.assertEqual(set(options(())),{'home','inner','blue'})
        for block,node,turn in [('green-purple','green','LEFT'),('red-home','red','RIGHT')]:
            spec = plan('home',blocked={block})
            self.assertEqual(checked(spec)[node],turn)
            self.assertNotIn(block,edges(spec))
        with self.assertRaises(ValueError):
            plan('blue','STRAIGHT','STRAIGHT',{'green-purple'})
        self.assertFalse(options({'green-inner','green-purple'}))
        self.assertEqual(set(options({'red-home','red-outer'})),{'inner','blue'})

    def test_http(self):
        http = serve(self.store,'127.0.0.1',0)
        try:
            def request(method,path,body=None):
                c = HTTPConnection('127.0.0.1',http.server_port,timeout=2)
                c.request(method,path,json.dumps(body) if body else None,{'Content-Type':'application/json'})
                r = c.getresponse()
                data = r.read()
                c.close()
                return r.status,data
            self.assertEqual(request('GET','/')[0],200)
            self.assertEqual(json.loads(request('GET','/map')[1])['observed']['source'],'observed')
            state = json.loads(request('GET','/state')[1])
            self.assertFalse({'owner','session','token','cmd'} & state.keys())
            self.assertEqual(request('POST','/start',self.msg)[0],404)
            self.assertEqual(request('POST','/proposal',self.msg)[0],202)
            self.assertEqual(request('POST','/proposal',self.msg)[0],409)
        finally:
            http.shutdown()
            http.server_close()
