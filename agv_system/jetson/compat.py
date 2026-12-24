"""Python 3.6 adapters for the generated, single-inference-worker bundle."""
import dataclasses
from enum import Enum
from functools import wraps
from time import monotonic


class StrEnum(str, Enum):
    def __str__(self):
        return self.value


def monotonic_ns():
    # This adapter only serves monotonic_ms(). Floor in the same units as Frame.
    # Truncating at nanoseconds first can make a new frame appear 1 ms in the future.
    return int(monotonic() * 1000) * 1_000_000


def shutdown(pool, future):
    # The drive service has at most one submitted job.
    if future is not None:
        future.cancel()
    pool.shutdown(wait=False)


def dataclass(*, kw_only=False, **options):
    def decorate(cls):
        cls = dataclasses.dataclass(**options)(cls)
        if kw_only:
            init = cls.__init__

            @wraps(init)
            def keywords(self, **kwargs):
                init(self, **kwargs)

            cls.__init__ = keywords
        return cls
    return decorate
