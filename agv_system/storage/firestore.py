"""9C Firestore adapter. Imported without the SDK by the offline test suite."""
import os

from ._database import StorageError
from ._wire import digest, validate_item
from .remote import RemoteError

COLLECTION = "jetank_agv_history_v1"
RPC_TIMEOUT = 5
FIELDS = {"item_id", "kind", "seq", "occurred_at", "payload"}


def failure(exc):
    # Do not surface service-account paths or SDK messages in the control API.
    if isinstance(exc, RemoteError):
        return str(exc)
    names = {cls.__name__ for cls in type(exc).__mro__}
    if names & {"Unauthenticated", "Unauthorized", "Forbidden", "PermissionDenied",
                "DefaultCredentialsError", "RefreshError", "FileNotFoundError", "PermissionError"}:
        return "AUTH"
    if names & {"TooManyRequests", "ResourceExhausted"}:
        return "QUOTA"
    if names & {"ServiceUnavailable", "DeadlineExceeded", "TransportError", "RetryError",
                "GatewayTimeout", "OSError", "Aborted", "InternalServerError"}:
        return "OFFLINE"
    if names & {"InvalidArgument", "OverflowError"}:
        return "INVALID_DATA"
    return "REMOTE_ERROR"


def connect():
    """Explicit history service only. Never discover a default app or ambient credentials."""
    key = os.getenv("JETANK_FIREBASE_KEY")
    if not key:
        raise RemoteError("CONFIG")
    try:
        import firebase_admin
        from firebase_admin import credentials, firestore
        # CloudSync owns one worker. Reconnect to the same named app after a timeout.
        try:
            app = firebase_admin.get_app("jetank-history")
        except ValueError:
            app = firebase_admin.initialize_app(credentials.Certificate(key), name="jetank-history")
        db = firestore.client(app=app)
        return FirestoreHistory(db.collection(COLLECTION), firestore.SERVER_TIMESTAMP)
    except (ImportError, AttributeError) as exc:
        raise RemoteError("CONFIG") from exc
    except ValueError as exc:
        raise RemoteError("AUTH") from exc
    except Exception as exc:
        raise RemoteError(failure(exc)) from exc


class FirestoreHistory:
    def __init__(self, collection, timestamp, device_id="AGV_01"):
        self.collection = collection
        self.timestamp = timestamp
        self.device_id = device_id

    def lookup(self, item_id):
        try:
            doc = self.collection.document(item_id).get(retry=None, timeout=RPC_TIMEOUT)
        except Exception as exc:
            raise RemoteError(failure(exc)) from exc
        if not doc.exists:
            return None
        try:
            data = doc.to_dict()
            if set(data) != FIELDS | {"device_id", "run_id", "uploaded_at"}:
                raise ValueError
            if data["device_id"] != self.device_id or data["item_id"] != item_id:
                raise ValueError
            item = {key: data[key] for key in FIELDS}
            validate_item(self.device_id, data["run_id"], item)
            if item["kind"] == "ATTACHMENT":
                raise RemoteError("ATTACHMENT_HELD")
            # Reuse the 4A comparison contract. No separate digest field is uploaded.
            return digest(item)
        except (KeyError, TypeError, ValueError, StorageError) as exc:
            raise RemoteError("ID_CONFLICT") from exc

    def put(self, job):
        if job.item["kind"] == "ATTACHMENT" or job.data is not None:
            raise RemoteError("ATTACHMENT_HELD")
        if job.device_id != self.device_id:
            raise RemoteError("ID_CONFLICT")
        try:
            validate_item(job.device_id, job.run_id, job.item)
            self.collection.document(job.item["item_id"]).create(
                dict(job.item, device_id=job.device_id, run_id=job.run_id, uploaded_at=self.timestamp),
                retry=None, timeout=RPC_TIMEOUT)
        except StorageError as exc:
            raise RemoteError("INVALID_DATA") from exc
        except Exception as exc:
            # Concurrent creation is resolved by transfer's mandatory second read.
            if type(exc).__name__ not in {"AlreadyExists", "Conflict"}:
                raise RemoteError(failure(exc)) from exc
