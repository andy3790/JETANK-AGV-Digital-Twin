"""Jetson client for the demo broker. Each connection owns its own bounded queues."""
from queue import Empty, Full, Queue
import socket
from threading import Event, Thread
from time import monotonic

from agv_system.transport.contract import EDGE, SERVER, PREFIX, TOPICS, Packet


class DemoLink:
    def __init__(self, broker, will, stop, broker_port=1883):
        self.broker_port = broker_port
        self.broker, self.will, self.stop = broker, will, stop
        self.ready, self.dead, self.closing = Event(), Event(), Event()
        self.inbox, self.outbox = Queue(96), Queue(96)
        self.error = None
        self.thread = Thread(target=self.run, daemon=True, name="mqtt")

    def start(self):
        self.thread.start()

    def send(self, packet):
        packet.check(EDGE)
        try:
            self.outbox.put_nowait(packet)
        except Full:
            self.dead.set()

    def receive(self):
        for _ in range(self.inbox.maxsize):
            try:
                yield self.inbox.get_nowait()
            except Empty:
                return

    def _packet(self, client, userdata, msg):
        # ACK the broker's small control packets promptly on Linux.
        if hasattr(socket, "TCP_QUICKACK"):
            sock = client.socket()
            if sock:
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
                except OSError:
                    pass
        packet = Packet(msg.topic, bytes(msg.payload), msg.qos, bool(msg.retain),
                        getattr(msg.properties, "MessageExpiryInterval", None))
        if packet.name == "cmd/stop":
            self.stop(packet)
        elif self.ready.is_set():
            try:
                self.inbox.put_nowait(packet)
            except Full:
                self.dead.set()

    def run(self):
        import paho.mqtt.client as mqtt
        from paho.mqtt.subscribeoptions import SubscribeOptions

        topics = [(PREFIX + name, SubscribeOptions(qos=spec.qos, retainAsPublished=True,
                                                   retainHandling=2))
                  for name, spec in TOPICS.items() if spec.publisher == SERVER]

        def connected(client, userdata, flags, reason, props):
            if reason != 0 or flags.get("session present"):
                raise ConnectionError("unexpected session")
            client.subscribe(topics)

        def subscribed(client, userdata, mid, granted, props):
            if [v.value for v in granted] != [option.QoS for _, option in topics]:
                raise ConnectionError("subscription rejected")
            self.ready.set()

        client = mqtt.Client(client_id=EDGE, protocol=mqtt.MQTTv5)
        client.max_queued_messages_set(96)
        client.will_set(self.will.topic, self.will.payload, self.will.qos, self.will.retain)
        client.on_connect = connected
        client.on_subscribe = subscribed
        client.on_message = self._packet
        try:
            client.connect(self.broker, self.broker_port, keepalive=5, clean_start=True)
            client.socket().setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            deadline = monotonic() + 5
            while not self.dead.is_set() and not self.closing.is_set():
                if client.loop(timeout=.002) != mqtt.MQTT_ERR_SUCCESS:
                    raise ConnectionError("broker disconnected")
                if not self.ready.is_set() and monotonic() > deadline:
                    raise TimeoutError("MQTT handshake")
                for _ in range(24):
                    try:
                        p = self.outbox.get_nowait()
                    except Empty:
                        break
                    if client.publish(p.topic, p.payload, p.qos, p.retain).rc != mqtt.MQTT_ERR_SUCCESS:
                        raise ConnectionError("send failed")
            if self.closing.is_set() and self.ready.is_set() and not self.dead.is_set():
                info = client.publish(self.will.topic, self.will.payload, self.will.qos, True)
                until = monotonic() + 1
                while not info.is_published() and monotonic() < until and not client.loop(.01):
                    pass
                if info.is_published():
                    client.disconnect()
        except Exception as exc:
            self.error = str(exc)
        finally:
            # A failed link must trigger the broker's will, never replay old commands.
            if client.socket() is not None:
                client.socket().close()
            self.dead.set()
