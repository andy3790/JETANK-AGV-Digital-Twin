"""One-shot direction plan for a supervised CCW run. This listener has no motor API."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import time


SIDES = {"green": {"LEFT": 0, "STRAIGHT": 1}, "red": {"STRAIGHT": 0, "RIGHT": 1}}


CW_SIDES = {"green":{"STRAIGHT":0,"RIGHT":1}, "red":{"LEFT":0,"STRAIGHT":1}}


def topic(tag):
    if not re.fullmatch(r"[A-Za-z0-9]{1,40}", tag):
        raise ValueError("trial name")
    return "jetank/field/v1/plan/" + tag


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def validate(plan, tag):
    topic(tag)
    if (not isinstance(plan, dict) or set(plan) != {"run", "green", "red"}
            or plan["run"] != tag or any(not isinstance(plan[key], str)
            or plan[key] not in allowed for key, allowed in SIDES.items())):
        raise ValueError("unsupported route")
    return plan


def parse(message, tag):
    if (message.topic != topic(tag) or message.retain or message.qos != 1
            or len(message.payload) > 192):
        raise ValueError("invalid message")
    return validate(json.loads(message.payload.decode("ascii"), object_pairs_hook=unique), tag)


def load_plan(folder, tag, now):
    topic(tag)
    data = json.loads((folder / (tag + ".route")).read_text(), object_pairs_hook=unique)
    age = now - data["accepted_at"]
    if not math.isfinite(age) or not 0 <= age < 180.:
        raise ValueError("expired route")
    if data.get("direction","ccw") == "ccw":
        return validate(data["plan"], tag)
    plan = data["plan"]
    if (data.get("direction") != "cw" or set(plan) != {"run","green","red"}
            or plan["run"] != tag or any(plan[k] not in opts for k,opts in CW_SIDES.items())):
        raise ValueError("invalid clockwise route")
    return plan


def listen(host, tag, folder):
    import paho.mqtt.client as mqtt
    name = topic(tag)
    target = folder / (tag + ".route")
    if target.exists() or (folder / (tag + ".done")).exists():
        raise ValueError("run name already used")
    client = mqtt.Client(clean_session=True)
    accepted = []
    until = time.monotonic() + 75.

    def receive(_, __, msg):
        if accepted or time.monotonic() >= until:
            return
        try:
            plan = parse(msg, tag)
        except ValueError:
            print("REJECT", tag, flush=True)
            return
        with target.open("x") as out:
            json.dump(dict(plan=plan, accepted_at=time.monotonic()), out)
        accepted.append(plan)
        print("ACCEPT", plan, flush=True)

    client.on_message = receive
    client.on_subscribe = lambda *_: print("LISTEN", name, flush=True)
    client.connect(host, int(os.getenv("JETANK_BROKER_PORT", "1883")), 20)
    try:
        client.subscribe(name, qos=1)
        while not accepted and time.monotonic() < until:
            if client.loop(timeout=.5) != mqtt.MQTT_ERR_SUCCESS:
                break
        if not accepted:
            raise RuntimeError("no valid plan")
    finally:
        client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("broker")
    parser.add_argument("run")
    args = parser.parse_args()
    listen(args.broker, args.run, Path(__file__).resolve().parent)
