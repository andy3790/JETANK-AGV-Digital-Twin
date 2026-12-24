"""The presentation CLI should work with a local broker and no certificate files."""
from threading import Event
from unittest import TestCase
from unittest.mock import MagicMock, patch

from agv_system.transport import MqttLink, SERVER
from . import __main__ as cli, runtime


class DemoBroker(TestCase):
    def test_default_endpoint_from_cli_to_link(self):
        calls = []

        def start(target, *args, **kwargs):
            if target is runtime.mqtt_loop:
                calls.append((args, kwargs))
            return MagicMock()

        argv = ["console", "--mqtt", "--store", "unused", "--video", "127.0.0.1:8089"]
        with patch("sys.argv", argv), patch.object(cli, "LocalHTTP"), \
                patch.object(cli, "start_worker", start), patch("builtins.print"):
            cli.main()
        [(args, kwargs)] = calls
        self.assertEqual(kwargs, {"host": "127.0.0.1", "port": 1883})
        done = Event()
        with patch.object(runtime, "MqttLink") as link:
            link.return_value.poll.side_effect = lambda: done.set() or []
            runtime.mqtt_loop(args[0], args[1], done, **kwargs)
        link.assert_called_once_with(SERVER, "127.0.0.1", 1883, demo=True)
        link.return_value.close.assert_called_once()

    def test_no_accidental_mixing_of_modes(self):
        with self.assertRaises(ValueError):
            MqttLink(SERVER, "127.0.0.1", 1883, demo=True, ca="unused")
        with self.assertRaises(ValueError):
            MqttLink(SERVER, "127.0.0.1", 8883, ca="unused")
