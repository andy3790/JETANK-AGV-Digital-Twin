"""MQTT smoke test. Only connects to a private child on loopback."""
import argparse
from datetime import datetime, timedelta, timezone
from ipaddress import ip_address
from pathlib import Path
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from agv_system.control import BootReport, Controller, StopReply
from . import AgvAdapter, ControlServer, EDGE, SERVER, Packet
from .mqtt import MqttLink, initialize


def certificates(folder):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    now = datetime.now(timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    issuer = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "3A ephemeral CA")])
    for name in ("ca", "broker", EDGE, SERVER):
        is_ca = name == "ca"
        key = ca_key if is_ca else ec.generate_private_key(ec.SECP256R1())
        subject = issuer if is_ca else x509.Name([
            x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        builder = (x509.CertificateBuilder().issuer_name(issuer).subject_name(subject)
                   .public_key(key.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - timedelta(minutes=1))
                   .not_valid_after(now + timedelta(hours=1))
                   .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), True))
        if name == "broker":
            builder = builder.add_extension(x509.SubjectAlternativeName([
                x509.IPAddress(ip_address("127.0.0.1"))]), False)
        cert = builder.sign(ca_key, hashes.SHA256())
        (folder / (name + ".pem")).write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        if not is_ca:
            path = folder / (name + ".key")
            path.touch(mode=0o600)
            path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                               serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))


def smoke(folder, *, demo=False):
    initialize()  # Windows must load Mosquitto's DLLs before other OpenSSL users
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if demo:
        config = f"listener {port} 127.0.0.1\nallow_anonymous true\npersistence false\n"
    else:
        certificates(folder)
        here = Path(__file__).parent
        shutil.copyfile(here / "jetank.acl", folder / "jetank.acl")
        config = (here / "mosquitto.conf.example").read_text().replace(
            "8883 192.168.50.5", f"{port} 127.0.0.1").replace("/etc/mosquitto/jetank/", "")
    (folder / "isolated.conf").write_text(config, encoding="ascii")
    clients = []
    server = ControlServer()
    edge = AgvAdapter(Controller("smoke"))
    screen = server.open_screen(operate=True, stop=True)
    start = monotonic()

    def ms():
        return int((monotonic() - start) * 1000)

    def connect(role, will=None, identity=None):
        identity = identity or role
        options = dict(demo=True) if demo else dict(
            ca=folder / "ca.pem", cert=folder / (identity + ".pem"), key=folder / (identity + ".key"))
        link = MqttLink(role, "127.0.0.1", port, **options,
                        will=will, on_stop=edge.enqueue_stop if role == EDGE else None)
        clients.append(link)
        return link

    def until(done, *, edge_up=True):
        deadline = monotonic() + 4
        while not done():
            if monotonic() > deadline:
                raise TimeoutError(f"broker roundtrip failed: {server.view(screen)}")
            for packet in rpi.poll(2):
                server.receive(packet)
            for packet in server.outgoing():
                rpi.publish(packet)
            if edge_up:
                for packet in agv.poll(2):
                    edge.receive(packet)
                result = edge.step(ms())
                if result.permit:
                    raise AssertionError("unexpected permit")
                for packet in edge.outgoing():
                    agv.publish(packet)

    def view():
        return server.view(screen)

    def launch():
        return subprocess.Popen(["mosquitto", "-c", "isolated.conf"], cwd=folder,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def wait_ready():
        for _ in range(100):
            if broker.poll() is not None:
                raise RuntimeError("private broker failed to start")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.1):
                    break
            except OSError:
                sleep(.02)
        else:
            raise TimeoutError("no loopback listener")

    broker = launch()
    try:
        wait_ready()
        rpi = connect(SERVER)
        server.connected()
        agv = connect(EDGE, edge.prepare())
        edge.connected(ms(), BootReport(False, True, True))
        until(lambda: view()["current"])
        server.claim(screen, view()["seen"])
        until(lambda: view()["owner"])
        # Explicit foreground screen test double, no heartbeat from the service.
        server.echo(screen, view()["seen"])
        until(lambda: view()["enabled"])
        cid = server.command(screen, view()["seen"], "OPEN_RUN", run_id="loopback",
                             environment_id="mock", map_version=None)
        until(lambda: server.acks.get(cid, {}).get("result") == "APPLIED"
              and view()["current"] and view()["state"]["run_id"] == "loopback")
        print("PASS loopback", "demo MQTT" if demo else "mTLS",
              "subscriptions, tick/state, CLAIM, echo, OPEN_RUN")
        agv.abort()
        until(lambda: not view()["current"], edge_up=False)
        if edge.connection_id is None or server._key not in server._retired:
            raise AssertionError("LWT missing")
        result = edge.disconnected(ms())
        edge.step(ms(), StopReply(result.stop.stop_id, "stop_returned"))
        agv = connect(EDGE, edge.prepare())
        edge.connected(ms())
        until(lambda: view()["current"])
        if (view()["owner"] or view()["state"]["state"] != "LINK_LOST"
                or view()["state"]["run_id"] != "loopback"):
            raise AssertionError("reconnect restored control or lost run")
        cid = server.stop(screen)
        until(lambda: server.acks.get(cid, {}).get("result") == "ACCEPTED")
        result = edge.step(ms())
        edge.step(ms(), StopReply(result.stop.stop_id, "stop_returned"))
        until(lambda: server.acks[cid]["result"] == "APPLIED")
        server.claim(screen, view()["seen"])
        until(lambda: view()["owner"])
        server.echo(screen, view()["seen"])
        until(lambda: view()["enabled"])
        broker.terminate()
        broker.wait(timeout=5)
        for link in (rpi, agv):
            deadline = monotonic() + 3
            try:
                while monotonic() < deadline:
                    link.poll(10)
            except ConnectionError:
                link.abort()
            else:
                raise AssertionError("broker shutdown not detected")
        server.disconnected()
        result = edge.disconnected(ms())
        edge.step(ms(), StopReply(result.stop.stop_id, "stop_returned"))
        broker = launch()
        wait_ready()
        rpi = connect(SERVER)
        server.connected()
        agv = connect(EDGE, edge.prepare())
        edge.connected(ms())
        until(lambda: view()["current"])
        if view()["owner"] or view()["state"]["session_id"] or view()["state"]["run_id"] != "loopback":
            raise AssertionError("unexpected authority after broker restart")
        print("PASS broker kill/restart, fresh reconciliation")
        offline = edge.offline()
        edge.disconnected(ms())
        try:
            agv.close(offline)
        finally:
            edge.step(ms())  # consume stops received while awaiting the PUBACK
        until(lambda: not view()["current"], edge_up=False)
        if server._key not in server._retired:
            raise AssertionError("missing offline")
        rpi.close()
        print("PASS LWT, fresh connection, preserved run, STOP ACKs, graceful offline")
        if demo:
            return
        # AGV certificate cannot publish downlink commands, even with RPi Client ID.
        denied = connect(SERVER, identity=EDGE)
        denied.publish(Packet.make("cmd/stop", dict(op="STOP", command_id="acl", reason="test")))
        try:
            denied.close()
        except ConnectionError as exc:
            if "publish refused 135" not in str(exc):
                raise
            print("PASS ACL denied downlink from AGV certificate (0x87)")
        else:
            raise AssertionError("broker failed to deny unauthorized publish")
    finally:
        for client in clients:
            client.abort()
        if broker.poll() is None:
            broker.terminate()
        broker.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="exercise the certificate-free demo")
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(dir=args.artifacts.resolve(), prefix="3a-test-") as temp:
        smoke(Path(temp), demo=args.demo)
