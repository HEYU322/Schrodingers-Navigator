"""Least-outstanding leases adapted from the existing GLEE dispatcher.

Leases cover upload through output release across all navigation processes.
The attempt owns the directory; a failed attempt never reuses its leases.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import threading
from uuid import uuid4

from runtime.episode_io import write_json_atomic
from .models import FlashWorldClient, GLEEClient
from .protocol import InferenceTimeout


class DispatchState:
    def __init__(self, config, kind):
        self.directory = Path(config["ipc_dir"])
        self.path = self.directory / (kind + "_routes.json")
        self.run_id = config["attempt_id"]
        self.names = [s["name"] for s in config["services"] if s["kind"] == kind]

    @contextmanager
    def locked(self):
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = json.loads(self.path.read_text()) if self.path.exists() else dict(
                run_id=self.run_id, names=self.names, leases={})
            if state["run_id"] != self.run_id or state["names"] != self.names:
                raise ValueError("Dispatcher belongs to another attempt/topology")
            yield state
            write_json_atomic(state, self.path)

    @contextmanager
    def lease(self):
        with self.locked() as state:
            counts = [sum(i == n for i in state["leases"].values()) for n in range(len(self.names))]
            index = min(range(len(counts)), key=lambda i: (counts[i], i))
            token = uuid4().hex
            state["leases"][token] = index
        try:
            yield index
        finally:
            with self.locked() as state:
                del state["leases"][token]


class GLEERouter:
    def __init__(self, config, device="cpu", visualize=False):
        self.dispatch = DispatchState(config, "glee")
        self.clients = [GLEEClient(e, device, visualize) for e in config["services"] if e["kind"] == "glee"]

    def perceive(self, *args, **kwargs):
        with self.dispatch.lease() as index:
            return self.clients[index].perceive(*args, **kwargs)


class FlashWorldRouter:
    def __init__(self, config):
        self.dispatch = DispatchState(config, "flashworld")
        self.clients = [FlashWorldClient(e) for e in config["services"] if e["kind"] == "flashworld"]
        self.queue_timeout = max(e["queue_timeout"] for e in config["services"])
        self.executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="nav-future")
        self.group_lock = threading.Lock()

    def generate_trajectory(self, **arguments):
        with self.dispatch.lease() as index:
            return self.clients[index].generate_trajectory(**arguments)

    def generate_trajectories(self, requests):
        if len(requests) != 3 or [r["identity"].trajectory_id for r in requests] != ["L", "R", "U"]:
            raise ValueError("Future requests must be ordered L/R/U")
        if not self.group_lock.acquire(timeout=self.queue_timeout):
            raise InferenceTimeout("client imagination queue timeout")
        futures = []
        try:
            futures = [self.executor.submit(self.generate_trajectory, **request) for request in requests]
            return [future.result() for future in futures]
        finally:
            for future in futures:
                try:
                    future.result()
                except Exception:
                    pass
            self.group_lock.release()

    def close(self):
        self.executor.shutdown(wait=True)
