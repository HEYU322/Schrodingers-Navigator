"""Existing bounded service loop: one model and one executing request per replica."""
import fcntl
import os
from pathlib import Path
import signal
import socket
import threading
import traceback

from runtime.episode_io import write_json_atomic
from .protocol import InferenceTimeout
from .transport import ArrayStore, cleanup, namespace, receive, send


class InferenceServer:
    def __init__(self, endpoint, model_factory):
        self.endpoint, self.model_factory = endpoint, model_factory
        self.prefix = namespace(endpoint["run_id"], endpoint["socket"])
        self.stop = threading.Event()
        self.model_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(endpoint["queue_limit"] + 1)
        self.active, self.threads = set(), set()
        self.directory = Path(endpoint["run_dir"]) / endpoint["name"]

    def _fatal_timeout(self):
        print("Inference execution deadline exceeded", flush=True)
        os._exit(70)  # CUDA calls cannot safely be cancelled in a Python thread.

    def _handle(self, conn):
        e = self.endpoint
        request_id, prefix, registered, success = "unknown", None, False, False
        try:
            conn.settimeout(e["io_timeout"])
            hello = receive(conn)
            request_id = hello.get("request_id", "")
            if (hello.get("run_id") != e["run_id"]
                    or len(request_id) != 32 or any(c not in "0123456789abcdef" for c in request_id)):
                raise ValueError("Invalid run identity or request UUID")
            with self.state_lock:
                if request_id in self.active:
                    raise ValueError("Duplicate in-flight request UUID")
                self.active.add(request_id)
                registered = True
            prefix = self.prefix + request_id + "_"
            if not self.model_lock.acquire(timeout=e["queue_timeout"]):
                raise InferenceTimeout("model queue timeout")
            try:
                if self.stop.is_set():
                    raise RuntimeError("Service stopping")
                conn.settimeout(e["io_timeout"])
                send(conn, dict(status="upload", request_id=request_id))
                conn.settimeout(e["io_timeout"])
                message = receive(conn)
                payload = ArrayStore(prefix + "i_", e["max_shm_bytes"]).decode(message["payload"])
                cleanup(prefix + "i_")
                if e["kind"] == "flashworld" and payload["identity"]["request_id"] != request_id:
                    raise ValueError("Payload and transport request identities differ")
                watchdog = threading.Timer(e["execution_timeout"], self._fatal_timeout)
                watchdog.daemon = True
                watchdog.start()
                try:
                    result = self.model(payload)
                finally:
                    watchdog.cancel()
                result_tree = ArrayStore(prefix + "o_", e["max_shm_bytes"]).encode(result)
            finally:
                self.model_lock.release()
            conn.settimeout(e["io_timeout"])
            send(conn, dict(status="ok", request_id=request_id, payload=result_tree))
            conn.settimeout(e["io_timeout"])
            if receive(conn) != {"status": "ack", "request_id": request_id}:
                raise ValueError("Invalid output ACK")
            success = True
        except Exception as exc:
            traceback.print_exc()
            try:
                conn.settimeout(e["io_timeout"])
                send(conn, dict(status="error", request_id=request_id,
                    error_type="timeout" if isinstance(exc, InferenceTimeout) else "inference",
                    error=type(exc).__name__ + "; see service log"))
            except (OSError, EOFError):
                pass
        finally:
            if prefix:
                cleanup(prefix)
            with self.state_lock:
                if registered:
                    self.active.remove(request_id)
            self.slots.release()
            if success:
                try:
                    conn.settimeout(e["io_timeout"])
                    send(conn, dict(status="released", request_id=request_id))
                except OSError:
                    pass
            conn.close()
            with self.state_lock:
                self.threads.discard(threading.current_thread())

    def serve(self):
        e = self.endpoint
        self.directory.mkdir(parents=True, exist_ok=True)
        socket_path = Path(e["socket"])
        socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if socket_path.parent.stat().st_mode & 0o077:
            raise ValueError("Socket directory must be private")
        lock = open(str(socket_path) + ".lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError("Service socket already owned")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        ready_path = self.directory / "ready.json"
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *_: self.stop.set())
        try:
            ready_path.unlink(missing_ok=True)
            cleanup(self.prefix)
            socket_path.unlink(missing_ok=True)
            self.model = self.model_factory()
            if self.stop.is_set():
                return
            listener.bind(str(socket_path))
            os.chmod(socket_path, 0o600)
            listener.listen(e["queue_limit"] + 1)
            listener.settimeout(.2)
            write_json_atomic(dict(pid=os.getpid(), run_id=e["run_id"], name=e["name"],
                                   load_count=1), ready_path)
            while not self.stop.is_set():
                try:
                    conn, _ = listener.accept()
                except socket.timeout:
                    continue
                if not self.slots.acquire(blocking=False):
                    conn.close()
                    continue
                thread = threading.Thread(target=self._handle, args=(conn,), daemon=True)
                with self.state_lock:
                    self.threads.add(thread)
                thread.start()
        finally:
            self.stop.set()
            listener.close()
            while True:
                with self.state_lock:
                    threads = list(self.threads)
                if not threads:
                    break
                for thread in threads:
                    thread.join(.2)
            cleanup(self.prefix)
            ready_path.unlink(missing_ok=True)
            socket_path.unlink(missing_ok=True)
            lock.close()
