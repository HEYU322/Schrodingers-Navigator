"""AF_UNIX JSON control frames + POSIX shared memory array trees.

Only trusted same-user local processes may connect (private socket directory).
Each request has an exclusive namespace. Inputs are copied before inference;
outputs are copied before ACK. Both peers may unlink idempotently on failure.
"""
import hashlib
import inspect
import json
import math
from multiprocessing import shared_memory, resource_tracker
import os
from pathlib import Path
import socket
import struct
import time
import uuid

import numpy as np

from .protocol import InferenceError, InferenceTimeout

MAX_CONTROL = 4 * 1024**2
_TRACK_SUPPORTED = "track" in inspect.signature(shared_memory.SharedMemory).parameters


def namespace(run_id, socket_path):
    digest = hashlib.sha256((run_id + "\0" + socket_path).encode()).hexdigest()[:20]
    return "nav_" + digest + "_"


def open_shm(**kwargs):
    if _TRACK_SUPPORTED:
        return shared_memory.SharedMemory(**kwargs, track=False)
    shm = shared_memory.SharedMemory(**kwargs)
    # Independent Python 3.10/3.11 trackers must not delete another peer's arrays.
    # Unlink below uses the same POSIX primitive as SharedMemory.unlink, without
    # sending a second unregister to the legacy resource tracker.
    resource_tracker.unregister(shm._name, "shared_memory")
    return shm


def unlink(name):
    try:
        shared_memory._posixshmem.shm_unlink("/" + name.lstrip("/"))
    except FileNotFoundError:
        pass


def cleanup(prefix):
    """Only call for an admitted request or under the service's exclusive lock."""
    for path in Path("/dev/shm").glob(prefix + "*"):
        unlink(path.name)



class ArrayStore:
    def __init__(self, prefix, max_bytes):
        self.prefix, self.max_bytes = prefix, max_bytes
        self.total = 0
        self.names = []

    def encode(self, value):
        tensor = type(value).__module__.startswith("torch") and hasattr(value, "detach")
        if tensor:
            return {"tensor": self.encode(value.detach().cpu().numpy())}
        if isinstance(value, np.ndarray):
            if value.dtype.hasobject or value.dtype.fields:
                raise TypeError("Object/structured arrays are not transportable")
            array = np.ascontiguousarray(value)
            self.total += max(1, array.nbytes)
            if self.total > self.max_bytes:
                raise InferenceError("request shared-memory budget exceeded")
            # fstatvfs prevents SIGBUS on a full tmpfs in ordinary operation.
            if max(1, array.nbytes) > os.statvfs("/dev/shm").f_bavail * os.statvfs("/dev/shm").f_frsize:
                raise InferenceError("insufficient /dev/shm capacity")
            name = self.prefix + str(len(self.names))
            shm = open_shm(name=name, create=True, size=max(1, array.nbytes))
            self.names.append(name)
            try:
                np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)[...] = array
            finally:
                shm.close()
            return {"array": name, "shape": list(value.shape), "dtype": array.dtype.str}
        if isinstance(value, np.generic):
            return self.encode(np.asarray(value))
        if isinstance(value, tuple):
            return {"tuple": [self.encode(x) for x in value]}
        if isinstance(value, list):
            return {"list": [self.encode(x) for x in value]}
        if isinstance(value, dict):
            if any(not isinstance(k, str) for k in value):
                raise TypeError("Only string dictionary keys are supported")
            return {"dict": [[k, self.encode(v)] for k, v in value.items()]}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported transport type: {type(value).__name__}")

    def decode(self, value):
        if not isinstance(value, dict):
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            raise ValueError("Malformed array tree")
        if "array" in value:
            name = value["array"]
            if not name.startswith(self.prefix) or not name[len(self.prefix):].isdigit():
                raise ValueError("Shared memory outside request namespace")
            dtype, shape = np.dtype(value["dtype"]), value["shape"]
            if dtype.hasobject or dtype.fields or len(shape) > 16 or any(type(n) != int or n < 0 for n in shape):
                raise ValueError("Invalid shared-memory shape/dtype")
            size = math.prod(shape) * dtype.itemsize
            self.total += max(1, size)
            if self.total > self.max_bytes:
                raise ValueError("Shared-memory receive budget exceeded")
            shm = open_shm(name=name)
            try:
                if shm.size != max(1, size):
                    raise ValueError("Shared-memory size mismatch")
                return np.ndarray(shape, dtype=dtype, buffer=shm.buf).copy()
            finally:
                shm.close()
        if "tensor" in value:
            import torch
            return torch.from_numpy(self.decode(value["tensor"]))
        if "tuple" in value:
            return tuple(self.decode(x) for x in value["tuple"])
        if "list" in value:
            return [self.decode(x) for x in value["list"]]
        if "dict" in value:
            return {k: self.decode(v) for k, v in value["dict"]}
        raise ValueError("Unknown transport tree tag")

    def close(self):
        for name in self.names:
            unlink(name)


def send(sock, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > MAX_CONTROL:
        raise ValueError("Control message too large; arrays must use shared memory")
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def receive(sock):
    # One absolute deadline even if a peer trickles a fragmented control frame.
    deadline = time.monotonic() + (sock.gettimeout() or 30)
    def read(size):
        chunks = bytearray()
        while len(chunks) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise socket.timeout("Control frame deadline")
            sock.settimeout(remaining)
            part = sock.recv(size - len(chunks))
            if not part:
                raise EOFError("Inference peer disconnected")
            chunks.extend(part)
        return chunks
    length = struct.unpack("!I", read(4))[0]
    if length > MAX_CONTROL:
        raise ValueError("Control frame too large")
    return json.loads(read(length))


def checked(message, request_id):
    if message.get("request_id") != request_id:
        raise InferenceError(f"{request_id}: response identity mismatch")
    if message.get("status") == "error":
        error = InferenceTimeout if message.get("error_type") == "timeout" else InferenceError
        raise error(f"{request_id}: {message.get('error')}")
    return message


class RPCClient:
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def call(self, payload, request_id=None):
        e = self.endpoint
        request_id = request_id or uuid.uuid4().hex
        if len(request_id) != 32 or any(c not in "0123456789abcdef" for c in request_id):
            raise ValueError("Invalid request UUID")
        prefix = namespace(e["run_id"], e["socket"]) + request_id + "_"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        admitted = False
        try:
            sock.settimeout(e["io_timeout"])
            sock.connect(e["socket"])
            send(sock, dict(run_id=e["run_id"], request_id=request_id))
            sock.settimeout(e["queue_timeout"] + e["io_timeout"])
            ready = checked(receive(sock), request_id)
            if ready["status"] != "upload":
                raise InferenceError(f"{request_id}: expected upload grant")
            admitted = True
            store = ArrayStore(prefix + "i_", e["max_shm_bytes"])
            encoded = store.encode(payload)
            sock.settimeout(e["io_timeout"])
            send(sock, {"payload": encoded})
            sock.settimeout(e["execution_timeout"] + 2 * e["io_timeout"])
            reply = checked(receive(sock), request_id)
            if reply["status"] != "ok":
                raise InferenceError(f"{request_id}: invalid inference response")
            output = ArrayStore(prefix + "o_", e["max_shm_bytes"]).decode(reply["payload"])
            sock.settimeout(e["io_timeout"])
            send(sock, {"status": "ack", "request_id": request_id})
            # Wait until the server has released output SHM before reporting success.
            released = checked(receive(sock), request_id)
            if released.get("status") != "released":
                raise InferenceError(f"{request_id}: missing cleanup confirmation")
            return output

        except InferenceError:
            raise
        except (socket.timeout, TimeoutError) as exc:
            raise InferenceTimeout(f"{request_id}: inference transport timeout") from exc
        except Exception as exc:
            raise InferenceError(f"{request_id}: {type(exc).__name__}: {exc}") from exc
        finally:
            sock.close()
            if admitted:
                cleanup(prefix)
