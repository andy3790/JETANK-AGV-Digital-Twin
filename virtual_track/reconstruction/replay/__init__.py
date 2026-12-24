"""Read-only JETANK handoff replay. No hardware or model runtime is imported."""

from ._session import Session
from .audit import audit

__all__ = ["Session", "audit", "iter_frames", "iter_motors", "iter_events", "iter_timeline"]


def iter_frames(session_key, *, root=None):
    """Yield driving frames in capture order, decoding one archive member at a time."""
    yield from Session(session_key, root=root).iter_frames()


def iter_motors(session_key, *, root=None):
    """Yield motor worker reports in mono_s order, including stops and expiry."""
    yield from Session(session_key, root=root).iter_motors()


def iter_events(session_key, *, root=None):
    """Yield events with both their log time and original clip anchor."""
    yield from Session(session_key, root=root).iter_events()


def iter_timeline(session_key, *, root=None):
    """Yield all records in session time order, including post-stop images."""
    yield from Session(session_key, root=root).iter_timeline()
