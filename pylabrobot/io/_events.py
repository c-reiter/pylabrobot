"""Shared transport events. Keep binary data lossless and JSON serializable."""

import asyncio
import time
from typing import Any, Callable, Optional, Tuple, TypeVar

from pylabrobot.events import emit_event, is_event_bus_active
from pylabrobot.io.capture import Command, capturer

T = TypeVar("T")


class TransportCommand(Command):
  """A capture command whose control setting is safe to publish."""

  data: str


def record_operation(command: TransportCommand) -> None:
  """Keep non-frame controls such as flow settings in the diagnostic stream."""
  if is_event_bus_active():
    emit_event(
      "io.operation",
      transport=command.module,
      operation=command.action,
      device_id=command.device_id,
      data=command.data,
      observed_at_us=time.time_ns() // 1000,
    )
  capturer.record(command)


def timed_call(function: Callable[..., T], *args: Any) -> Tuple[T, int]:
  """Sample Unix microseconds on the worker before returning to the event loop."""
  result = function(*args)
  return result, time.time_ns() // 1000


async def observe_completion(future: "asyncio.Future[T]", publish: Callable[[T], None]) -> T:
  """Publish a completed transfer once, even if its waiting task was cancelled.

  The callback inherits the submitting context. A later caller must not receive the
  event for a frame already consumed by this operation.
  """

  def completed(done: "asyncio.Future[T]") -> None:
    if not done.cancelled() and done.exception() is None:
      publish(done.result())

  try:
    value = await asyncio.shield(future)
  except asyncio.CancelledError:
    future.add_done_callback(completed)
    raise
  publish(value)
  return value


def emit_frame(
  name: str,
  transport: str,
  operation: str,
  device: str,
  device_id: str,
  payload: bytes,
  *,
  observed_at_us: Optional[int] = None,
) -> None:
  """Publish an attempted or completed transfer, retaining the original display field."""
  if not is_event_bus_active():
    return
  if observed_at_us is None:
    observed_at_us = time.time_ns() // 1000
  payload_hex = payload.hex()
  display = (
    payload.decode("utf-8", errors="backslashreplace")
    if transport in ("serial", "usb")
    else payload_hex
  )
  emit_event(
    name,
    transport=transport,
    operation=operation,
    device=device,
    device_id=device_id,
    observed_at_us=observed_at_us,
    payload_hex=payload_hex,
    data=display,
  )


def emit_metadata(transport: str, event: str, operation: str, **fields: int) -> None:
  """Emit status metadata only. Never include URLs, arguments, headers or bodies."""
  if is_event_bus_active():
    emit_event(
      event,
      transport=transport,
      operation=operation,
      observed_at_us=time.time_ns() // 1000,
      **fields,
    )
