"""Headless Chrome smoke and timing. All fixtures stay on loopback."""
import argparse
from pathlib import Path
import subprocess
from threading import Thread
from time import sleep
from unittest.mock import patch

from . import core
from .server import server
from .test_approved import approved, synthetic
from .test_twin import network, sample, simulated_twin


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--three",type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    with approved():
        packet=synthetic()
        packet["console"]["destination_available"]=False
        requests=[]
        rounds=iter(("graph","weak","connected"))

        def live(twin,generation):
            case=next(rounds)
            if case=="graph":
                twin.receive(generation,1,**packet)
                return
            if case=="weak":
                p=sample()
                p["console"]["last_confirmed"]="합성 저신뢰"
                weak=dict(session_key="r", frame_id=1, valid=True, confidence=.1)
                with patch.object(core,"estimate_poses",return_value=iter([weak])):
                    twin.receive(generation,1,**p)
                return
            for i in range(1,501):
                if generation!=twin.generation:
                    return
                p=sample(i)
                network(p)
                p["console"]["last_confirmed"]="합성 7C 접수 대역"
                twin.receive(generation,i,**p)
                sleep(.05)

        def destination(intent):
            requests.append(intent)
            return True

        with server(simulated_twin(destination),args.root,three=args.three,live=live) as http:
            worker=Thread(target=http.serve_forever)
            worker.start()
            try:
                subprocess.run(["node",Path(__file__).with_name("test_browser.cjs"),
                                f"http://127.0.0.1:{http.server_port}/",args.out,
                                "Three.js" if args.three else "Canvas"],check=True,timeout=90)
                if len(requests)!=1 or requests[0]["destination_id"]!="stop-B":
                    raise AssertionError(requests)
            finally:
                http.shutdown()
                worker.join()


if __name__=="__main__":
    main()
