"""Exercise transport diagnostics with fake devices and no network connections."""

import asyncio
import io
import json
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from unittest.mock import AsyncMock, Mock, patch

from pylabrobot.events import EventBus, PLREvent, event_context, use_event_bus
from pylabrobot.io.command_line import CommandLineTransport
from pylabrobot.io.hid import HID
from pylabrobot.io.http import HTTP
from pylabrobot.io.serial import Serial
from pylabrobot.io.socket import Socket


class DiagnosticEvents(unittest.IsolatedAsyncioTestCase):
  """Check what observers see, including failures and sensitive transports."""

  def setUp(self) -> None:
    self.bus = EventBus()
    self.events: list[PLREvent] = []
    self.bus.subscribe(self.events.append)

  def names(self) -> list[str]:
    return [event.name for event in self.events]

  async def test_binary_frames_and_failed_writes(self) -> None:
    """Only a completed write has a matching completion event."""
    port = Serial("example", port="test-port")
    device = Mock()
    port._ser = device
    frame = b"\x00\xff\\x41\\\x80"

    def write(data: bytes) -> int:
      self.assertEqual(self.names(), ["io.dispatch"])
      return len(data)

    device.write.side_effect = write
    device.read.side_effect = [frame, b""]
    with ThreadPoolExecutor(max_workers=1) as executor, use_event_bus(self.bus):
      port._executor = executor
      await port.write(frame)
      self.assertEqual(await port.read(len(frame)), frame)
      self.assertEqual(await port.read(), b"")
      device.write.side_effect = None
      device.write.return_value = 1
      with self.assertRaises(OSError):
        await port.write(frame)
    self.assertEqual(self.names(), ["io.dispatch", "io.write", "io.read", "io.dispatch"])
    for event in self.events:
      data = json.loads(json.dumps(event.as_dict()))["data"]
      self.assertEqual(bytes.fromhex(data["payload_hex"]), frame)
      self.assertIsInstance(data["observed_at_us"], int)
      self.assertEqual(data["device_id"], "test-port")

  async def test_hid_report_id_and_short_report(self) -> None:
    """The ID byte belongs to the frame on the wire."""
    hid = HID("example", 1, 2)
    hid.device = Mock()
    hid.device.send_feature_report.side_effect = [3, 1]
    with ThreadPoolExecutor(max_workers=1) as executor, use_event_bus(self.bus):
      hid._executor = executor
      await hid.send_feature_report(b"\x80\xff", report_id=b"\x01")
      with self.assertRaises(OSError):
        await hid.send_feature_report(b"\x00")
    self.assertEqual(self.names(), ["io.dispatch", "io.write", "io.dispatch"])
    self.assertEqual([e.data["payload_hex"] for e in self.events], ["0180ff", "0180ff", "0000"])

  async def test_socket_drain_failure(self) -> None:
    """An attempted write is visible before a failed drain."""
    sock = Socket("example", "memory-only", 0)
    writer = Mock(spec=asyncio.StreamWriter)
    writer.drain.side_effect = ConnectionResetError()
    sock._writer = writer
    with use_event_bus(self.bus), self.assertRaises(ConnectionResetError):
      await sock.write(b"\xf2")
    self.assertEqual(self.names(), ["io.dispatch"])
    self.assertEqual(self.events[0].data["payload_hex"], "f2")

  async def test_http_worker_context_and_metadata_only(self) -> None:
    """No URL, headers, or request or response body may escape into diagnostics."""
    http = HTTP("example", "http://example.invalid", headers={"Authorization": "secret"})
    await http.setup()
    self.addAsyncCleanup(http.stop)
    error = urllib.error.HTTPError(
      "http://example.invalid/secret", 401, "secret", Message(), io.BytesIO(b"secret")
    )
    with use_event_bus(self.bus), event_context(correlation=42):
      with patch("urllib.request.urlopen", side_effect=error), self.assertRaises(RuntimeError):
        await http.request("post", "/secret", {"token": "secret"})
      with patch("urllib.request.build_opener") as opener:
        response = opener.return_value.open.return_value
        response.code = 201
        response.headers = {"Cookie": "secret"}
        response.read.return_value = b"secret"
        await http.request_raw("post", "/secret", b"secret")
    self.assertEqual(self.names(), ["io.dispatch", "io.response_headers"] * 2)
    self.assertEqual([e.data.get("status") for e in self.events], [None, 401, None, 201])
    self.assertTrue(all(e.context == {"correlation": 42} for e in self.events))
    self.assertNotIn("secret", json.dumps([e.as_dict() for e in self.events]))

  async def test_process_metadata_only(self) -> None:
    """Arguments, executable and process output stay out of diagnostics."""
    cli = CommandLineTransport("secret", "secret")
    cli._is_setup = True
    child = Mock(returncode=7, communicate=AsyncMock(return_value=(b"secret", b"secret")))
    with use_event_bus(self.bus), patch("asyncio.create_subprocess_exec", return_value=child):
      await cli.run(["secret"], timeout=1)
    self.assertEqual(self.names(), ["io.dispatch", "io.returned"])
    self.assertEqual(self.events[-1].data["returncode"], 7)
    self.assertNotIn("secret", json.dumps([e.as_dict() for e in self.events]))
