"""Coordinator-owned services sharing the process lifetime fence with workers."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from runtime.episode_io import write_json_atomic

ROOT = Path(__file__).resolve().parents[1]


class ServicePool:
    def __init__(self, args, info, attempt, devices, fence, command_factory=None):
        self.args, self.attempt, self.fence = args, attempt, fence
        self.devices = {d['index']: d for d in devices}
        self.command_factory = command_factory
        self.children, self.logs = [], []
        self.ipc = Path('/tmp') / f"nav-{os.getuid()}-{info['run_id']}"
        self.config = dict(run_id=info['run_id'], attempt_id=attempt['attempt_id'],
                           ipc_dir=str(self.ipc), groups=args.shared_topology['groups'], services=[])
        self.directory = args.output_dir / 'attempts' / attempt['attempt_id'] / 'services'
        self.path = self.directory / 'config.json'
        attempt['services'] = []

    def _clean_ipc(self):
        from .transport import cleanup, namespace
        if self.ipc.is_symlink():
            raise ValueError('Refusing a symlink as IPC directory.')
        if self.ipc.exists():
            if self.ipc.stat().st_uid != os.getuid() or self.ipc.stat().st_mode & 0o077:
                raise ValueError('IPC directory is not owned and private.')
            saved = self.ipc / 'endpoints.json'
            if saved.exists():
                for endpoint in json.loads(saved.read_text()):
                    if (Path(endpoint['socket']).parent != self.ipc
                            or endpoint['run_id'] != self.config['run_id']):
                        raise ValueError('Invalid stale IPC endpoint.')
                    cleanup(namespace(endpoint['run_id'], endpoint['socket']))
            shutil.rmtree(self.ipc)

    def start(self):
        # Exclusive lifetime fence: no previous workers or services can remain.
        self._clean_ipc()
        self.ipc.mkdir(mode=0o700)
        for group in self.config['groups']:
            (self.ipc / f"group_{group['group_id']}").mkdir(mode=0o700)
        for kind in ('glee', 'flashworld'):
            groups = [group for group in self.config['groups'] for _ in group[kind]]
            for index, gpu in enumerate(self.args.shared_topology[kind]):
                group = groups[index]
                name = f'{kind}_{index}'
                self.config['services'].append(dict(name=name, kind=kind, gpu=gpu, group_id=group['group_id'],
                    device='cuda:0', socket=str(self.ipc / (name + '.sock')),
                    run_id=self.config['run_id'], run_dir=str(self.directory),
                    queue_limit=max(3, len(group['nav']) * 3),
                    queue_timeout=self.args.queue_timeout, execution_timeout=self.args.service_timeout,
                    io_timeout=self.args.io_timeout, max_shm_bytes=self.args.max_shm_mib * 1024**2))
        write_json_atomic(self.config['services'], self.ipc / 'endpoints.json')
        write_json_atomic(self.config, self.path)
        import fcntl
        fcntl.flock(self.fence, fcntl.LOCK_SH)
        for endpoint in self.config['services']:
            log = (self.directory / (endpoint['name'] + '.log')).open('a')
            self.logs.append(log)
            command = [sys.executable, '-m', 'shared_inference.service', '--config', str(self.path),
                       '--name', endpoint['name'], '--parent-pid', str(os.getpid()),
                       '--fence-fd', str(self.fence.fileno())]
            if self.command_factory is not None:
                command = self.command_factory(command)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.devices[endpoint['gpu']]['uuid'],
                       PYTHONUNBUFFERED='1')
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log,
                pass_fds=(self.fence.fileno(),), start_new_session=True)
            self.children.append(process)
            self.attempt['services'].append(dict(name=endpoint['name'], kind=endpoint['kind'],
                gpu=endpoint['gpu'], group_id=endpoint['group_id'], pid=process.pid, load_count=0, returncode=None))
        deadline = time.monotonic() + self.args.service_start_timeout
        while True:
            self.check()
            for endpoint, entry in zip(self.config['services'], self.attempt['services']):
                path = self.directory / endpoint['name'] / 'ready.json'
                if path.exists():
                    ready = json.loads(path.read_text())
                    if ready != dict(pid=entry['pid'], run_id=endpoint['run_id'], name=entry['name'], load_count=1):
                        raise RuntimeError('Service readiness identity mismatch.')
                    entry['load_count'] = 1
            if all(e['load_count'] == 1 for e in self.attempt['services']):
                return
            if time.monotonic() >= deadline:
                raise TimeoutError('Shared model startup deadline exceeded; see service logs.')
            time.sleep(.1)

    def check(self):
        for entry, process in zip(self.attempt['services'], self.children):
            code = process.poll()
            if code is not None:
                raise RuntimeError(f"Service {entry['name']} exited {code}; see its log.")

    def close(self, graceful=False):
        for process in self.children:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + (self.args.service_timeout if graceful else 5)
        for entry, process in zip(self.attempt['services'], self.children):
            try:
                process.wait(timeout=max(.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            entry['returncode'] = process.returncode
        for log in self.logs:
            log.close()
        for endpoint in self.config['services']:
            (self.directory / endpoint['name'] / 'ready.json').unlink(missing_ok=True)
        self._clean_ipc()
        if graceful and any(e['returncode'] != 0 for e in self.attempt['services']):
            raise RuntimeError('Shared service failed during shutdown; see its log.')


def main(model_factory=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--fence-fd', type=int, required=True)
    args = parser.parse_args()
    from runtime.scheduler import child_guard
    # Unexpected coordinator death must also stop a replica stuck inside CUDA.
    # Normal coordinator shutdown still sends SIGTERM and drains the service.
    child_guard(args.parent_pid, signal.SIGKILL)
    os.fstat(args.fence_fd)
    config = json.loads(args.config.read_text())
    endpoint = next(e for e in config['services'] if e['name'] == args.name)
    from runtime.optimizations import apply_runtime
    runtime = apply_runtime(role="service")
    write_json_atomic(runtime, args.config.parent / args.name / 'runtime.json')
    from .models import create_model
    from .server import InferenceServer
    factory = create_model if model_factory is None else model_factory
    InferenceServer(endpoint, lambda: factory(endpoint)).serve()


if __name__ == '__main__':
    main()
