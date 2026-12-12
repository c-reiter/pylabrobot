import json
import os
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional
from unittest.mock import MagicMock, patch

from pylabrobot.io.capture import CaptureReader, start_capture, stop_capture
from pylabrobot.io.errors import ValidationError
from pylabrobot.io.serial import Serial, SerialValidator, _port_gone, find_serial_ports

try:
  import pty
  import termios
except ImportError:  # Windows
  termios = None  # type: ignore[assignment]


class TestSerialWrites(unittest.IsolatedAsyncioTestCase):
  """A short host write is not reported as a complete device command."""

  async def test_short_write_raises_before_recording_success(self) -> None:
    """The failure reaches the caller, which can close the incomplete exchange."""
    connection = Serial("test device", port="test-port")
    connection._ser = MagicMock()
    connection._ser.write.return_value = 2
    with ThreadPoolExecutor(max_workers=1) as executor:
      connection._executor = executor
      with patch("pylabrobot.io.serial.capturer.record") as record:
        with self.assertRaisesRegex(OSError, "sent 2 of 4 bytes"):
          await connection.write(b"test")
        record.assert_not_called()
    connection._executor = None


class TestSerialCapture(unittest.IsolatedAsyncioTestCase):
  """A capture holds each frame's bytes, so validation replays them unchanged."""

  async def test_binary_data_is_captured_and_replayed_as_the_bytes_it_was(self) -> None:
    """Bytes of a binary frame: above 0x7F, and backslashes that read as escape sequences, as valid
    ones (``\\n``, ``\\x41``) and as broken ones (``\\N``, ``\\x4G``, a last backslash)."""
    sent = b"\x80\x03\\n\\x41\xff"
    received = b"\x80\x06\x00\\N\\x4G\\"
    connection = Serial("test device", port="test-port")
    connection._ser = MagicMock()
    connection._ser.write.return_value = len(sent)
    connection._ser.read.return_value = received
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "serial.json"
      start_capture(path)
      try:
        with ThreadPoolExecutor(max_workers=1) as executor:
          connection._executor = executor
          await connection.write(sent)
          self.assertEqual(await connection.read(len(received)), received)
      finally:
        connection._executor = None
        stop_capture()
      recorded = [command["data"] for command in json.loads(path.read_text())["commands"]]
      self.assertEqual([data.encode("latin-1") for data in recorded], [sent, received])
      reader = CaptureReader(str(path))
      validator = SerialValidator(reader, "test device", port="test-port")
      await validator.write(sent)
      self.assertEqual(await validator.read(len(received)), received)
      reader.done()

  async def test_validation_refuses_a_write_with_other_bytes(self) -> None:
    """A write whose bytes differ from the captured frame fails validation."""
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "serial.json"
      command = {"module": "serial", "device_id": "test-port", "action": "write", "data": "A\r"}
      path.write_text(json.dumps({"version": "0", "commands": [command]}))
      reader = CaptureReader(str(path))
      validator = SerialValidator(reader, "test device", port="test-port")
      with patch("builtins.print"), self.assertRaises(ValidationError):
        await validator.write(b"A\\r")
      reader.reset()
      await validator.write(b"A\r")
      reader.done()


class FakePort:
  """A pyserial port whose USB-serial adapter can drop.

  Once dropped, every call fails as on macOS and termios no longer knows the descriptor, though
  the path is back, until the port is opened again.
  """

  def __init__(self) -> None:
    """An open port with a healthy adapter."""
    self.is_open = True
    self.gone = False
    self.opens = 0
    self.reopen_error: Optional[Exception] = None
    self.written: List[bytes] = []
    self.reply = b"ok\r"
    self.fault: Optional[Exception] = None
    self.timeout = 1.0
    self.dtr = False

  def fileno(self) -> int:
    """The port's file descriptor."""
    return 42

  def tcgetattr(self, fd: int) -> list:
    """termios' view of the descriptor: gone with the adapter."""
    if self.gone:
      raise termios.error(6, "Device not configured")
    return []

  def open(self) -> None:
    """Reopen the port by its path, which works once the adapter is back."""
    assert not self.is_open, "Port is already open."
    if self.reopen_error is not None:
      raise self.reopen_error
    self.is_open, self.gone = True, False
    self.opens += 1

  def close(self) -> None:
    """Close the port."""
    self.is_open = False

  def _check(self) -> None:
    """Fail as pyserial does on a closed port, a dropped adapter or an injected fault."""
    assert self.is_open, "Attempting to use a port that is not open"
    if self.gone:
      raise IOError("read failed: [Errno 6] Device not configured")
    if self.fault is not None:
      raise self.fault

  def write(self, data: bytes) -> int:
    """Send bytes."""
    self._check()
    self.written.append(data)
    return len(data)

  def read(self, size: int = 1) -> bytes:
    """Return the reply."""
    self._check()
    return self.reply

  def reset_input_buffer(self) -> None:
    """Discard input, which on a dropped adapter fails in termios."""
    if self.gone:
      raise termios.error(6, "Device not configured")
    self._check()


@unittest.skipIf(termios is None, "needs termios")
class TestSerialReopensAfterUsbDrop(unittest.IsolatedAsyncioTestCase):
  """A re-enumerated adapter comes back under the same path, and its old descriptor fails on every
  call: the port is reopened before the next operation, which never retries the failed one."""

  async def asyncSetUp(self) -> None:
    """Attach a fake port and an executor without opening a device."""
    self.port = FakePort()
    self.connection = Serial("test device", port="test-port")
    self.connection._ser = self.port  # type: ignore[assignment]
    self.executor = ThreadPoolExecutor(max_workers=1)
    self.connection._executor = self.executor
    tcgetattr = patch("pylabrobot.io.serial.termios.tcgetattr", self.port.tcgetattr)
    tcgetattr.start()
    self.addCleanup(tcgetattr.stop)

  async def asyncTearDown(self) -> None:
    """Release the executor."""
    self.connection._executor = None
    self.executor.shutdown()

  async def test_a_failure_on_a_gone_device_is_raised_and_the_next_call_reopens(self) -> None:
    self.port.gone = True
    with self.assertRaisesRegex(termios.error, "Device not configured"):
      await self.connection.reset_input_buffer()
    self.assertFalse(self.port.is_open)
    await self.connection.write(b"?\r")
    self.assertEqual(await self.connection.read(3), b"ok\r")
    self.assertEqual(self.port.opens, 1)
    self.assertEqual(self.port.written, [b"?\r"])

  async def test_a_write_to_a_gone_device_is_not_sent_again(self) -> None:
    """What the failed write did is unknown, so the reopened port only reads on."""
    self.port.gone = True
    with self.assertRaisesRegex(IOError, "Device not configured"):
      await self.connection.write(b"SO\r")
    self.assertEqual(await self.connection.read(3), b"ok\r")
    self.assertEqual(self.port.opens, 1)
    self.assertEqual(self.port.written, [])

  async def test_a_failure_on_a_healthy_port_does_not_reopen_it(self) -> None:
    self.port.fault = TimeoutError("Write timeout")
    with self.assertRaises(TimeoutError):
      await self.connection.write(b"?\r")
    self.port.fault = None
    await self.connection.write(b"?\r")
    self.assertTrue(self.port.is_open)
    self.assertEqual(self.port.opens, 0)
    self.assertEqual(self.port.written, [b"?\r"])

  async def test_a_reopen_that_fails_is_raised_and_tried_again_next_time(self) -> None:
    self.port.gone = True
    with self.assertRaises(IOError):
      await self.connection.read(3)
    self.port.reopen_error = IOError("could not open port test-port: No such file or directory")
    with self.assertRaisesRegex(IOError, "could not open port"):
      await self.connection.reset_input_buffer()
    self.port.reopen_error = None
    await self.connection.reset_input_buffer()
    self.assertEqual(await self.connection.read(3), b"ok\r")
    self.assertEqual(self.port.opens, 1)

  async def test_line_settings_reopen_too(self) -> None:
    self.port.gone = True
    with self.assertRaises(IOError):
      await self.connection.read(3)
    self.connection.dtr = True
    self.assertEqual(self.port.opens, 1)
    self.assertTrue(self.port.dtr)

  async def test_a_temporary_timeout_is_restored_while_the_adapter_is_still_away(self) -> None:
    """The read's error is what the caller sees, and the reopened port reads with the timeout
    it had before."""
    self.port.reopen_error = IOError("could not open port test-port: No such file or directory")
    with self.assertRaisesRegex(IOError, "Device not configured"):
      with self.connection.temporary_timeout(5.0):
        self.assertEqual(self.port.timeout, 5.0)
        self.port.gone = True
        await self.connection.read(3)
    self.assertEqual(self.port.timeout, 1.0)
    self.assertEqual(self.port.opens, 0)
    self.port.reopen_error = None
    self.assertEqual(await self.connection.read(3), b"ok\r")
    self.assertEqual(self.port.timeout, 1.0)
    self.assertEqual(self.port.opens, 1)


@unittest.skipIf(termios is None, "needs termios")
class TestPortGone(unittest.TestCase):
  """termios tells a terminal that still answers from a descriptor whose device has gone."""

  def test_a_terminal_is_there_and_a_closed_descriptor_is_gone(self) -> None:
    controller, terminal = pty.openpty()
    self.addCleanup(os.close, controller)
    port = MagicMock(is_open=True)
    port.fileno.return_value = terminal
    self.assertFalse(_port_gone(port))
    os.close(terminal)
    self.assertTrue(_port_gone(port))

  def test_a_closed_port_is_not_reported_gone(self) -> None:
    self.assertFalse(_port_gone(MagicMock(is_open=False)))


class TestSerialDiscovery(unittest.TestCase):
  def test_find_serial_ports_matches_multiple_vid_pid_pairs(self) -> None:
    ports = [
      types.SimpleNamespace(device="/dev/tty-one", vid=0x1234, pid=0x0001),
      types.SimpleNamespace(device="/dev/tty-two", vid=0x1234, pid=0x0002),
      types.SimpleNamespace(device="/dev/tty-other", vid=0x9999, pid=0x0001),
    ]
    serial_module = types.SimpleNamespace(
      tools=types.SimpleNamespace(
        list_ports=types.SimpleNamespace(comports=lambda: ports),
      )
    )

    with (
      patch("pylabrobot.io.serial.HAS_SERIAL", True),
      patch("pylabrobot.io.serial.serial", serial_module, create=True),
    ):
      discovered = find_serial_ports({(0x1234, 0x0001), (0x1234, 0x0002)})

    self.assertEqual(discovered, ["/dev/tty-one", "/dev/tty-two"])

  def test_find_serial_ports_can_require_a_usb_serial_number(self) -> None:
    """Two adapters of one kind are told apart by their USB serial numbers, spaces included."""
    ports = [
      types.SimpleNamespace(device="/dev/tty-one", vid=0x1234, pid=0x0001, serial_number="A1"),
      types.SimpleNamespace(device="/dev/tty-two", vid=0x1234, pid=0x0001, serial_number="B 2"),
      types.SimpleNamespace(device="/dev/tty-none", vid=0x1234, pid=0x0001, serial_number=None),
      types.SimpleNamespace(device="/dev/tty-other", vid=0x9999, pid=0x0001, serial_number="B 2"),
    ]
    serial_module = types.SimpleNamespace(
      tools=types.SimpleNamespace(
        list_ports=types.SimpleNamespace(comports=lambda: ports),
      )
    )

    with (
      patch("pylabrobot.io.serial.HAS_SERIAL", True),
      patch("pylabrobot.io.serial.serial", serial_module, create=True),
    ):
      discovered = find_serial_ports({(0x1234, 0x0001)}, serial_number="B 2")
      every = find_serial_ports({(0x1234, 0x0001)})

    self.assertEqual(discovered, ["/dev/tty-two"])
    self.assertEqual(every, ["/dev/tty-one", "/dev/tty-two", "/dev/tty-none"])

  def test_find_serial_ports_reports_missing_pyserial(self) -> None:
    with patch("pylabrobot.io.serial.HAS_SERIAL", False):
      with self.assertRaisesRegex(RuntimeError, "pyserial is not installed"):
        find_serial_ports({(0x1234, 0x0001)})
