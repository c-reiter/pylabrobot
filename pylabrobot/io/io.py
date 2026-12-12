from abc import ABC, abstractmethod
from typing import Optional, Protocol, runtime_checkable

from pylabrobot.serializer import SerializableMixin


@runtime_checkable
class TimestampedRead(Protocol):
  """An optional receipt a transport can attach to its returned bytes.

  A missing time is unknown. A missing clock label denotes the local host.
  """

  @property
  def observed_at_us(self) -> Optional[int]: ...

  @property
  def observation_clock(self) -> Optional[str]: ...


class IOBase(SerializableMixin, ABC):
  @abstractmethod
  async def setup(self, *args, **kwargs):
    """Open the link. Called before any read or write."""

  @abstractmethod
  async def stop(self):
    """Close the link."""

  @abstractmethod
  async def write(self, data: bytes, *args, **kwargs):
    pass

  @abstractmethod
  async def read(self, *args, **kwargs) -> bytes:
    pass

  def serialize(self):
    return {}
