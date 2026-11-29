"""Single-host episode coordinator. Only the coordinator commits episode results.

Inherited lifetime locks fence orphan workers even after SIGKILL of the launcher.
Pipes are private inherited descriptors; no network listener or persistent queue.
The atomic episode JSONs are the durable queue's only completion authority.
"""
from collections import deque
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from uuid import uuid4
from multiprocessing.connection import Connection, wait

from runtime.output import format_progress, save_progress, visualization_mode
from runtime.episode_io import (ResumeError, completed_episodes,
                                validate_episode_result, write_json_atomic)

ROOT = Path(__file__).resolve().parents[1]


def parse_gpus(value):
    result = []
    for token in str(value).split(','):
        token = token.strip()
        if not re.fullmatch(r'[0-9]+(?:-[0-9]+)?', token):
            raise ValueError('GPU IDs require comma-separated integers or ascending ranges.')
        parts = [int(x) for x in token.split('-')]
        if parts[-1] < parts[0] or parts[-1] - parts[0] > 255:
            raise ValueError('Invalid GPU range.')
        result.extend(range(parts[0], parts[-1] + 1))
    if len(set(result)) != len(result) or not 1 <= len(result) <= 8:
        raise ValueError('Select 1–8 distinct physical GPU IDs; duplicates are rejected.')
    return result


def gpu_inventory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
                             '--format=csv,noheader,nounits'], check=True, text=True, capture_output=True)
    inventory = {}
    for line in result.stdout.splitlines():
        index, uuid, name, total, free, utilization = [s.strip() for s in line.split(',')]
        inventory[int(index)] = dict(uuid=uuid, name=name, total_mib=int(total), free_mib=int(free),
                                     utilization=int(utilization))
    return inventory


def select_devices(ids, inventory, visible=None):
    """CLI IDs always mean nvidia-smi physical indices. Child CUDA:0 uses UUID."""
    if any(i not in inventory for i in ids):
        raise ValueError(f'Requested GPU unavailable: selected={ids}, physical={sorted(inventory)}')
    allowed = set(inventory)
    if visible is not None:
        allowed = set()
        for token in visible.split(','):
            token = token.strip()
            if token.isdigit() and int(token) in inventory:
                allowed.add(int(token))
            elif token.startswith('GPU-'):
                matches = [i for i, gpu in inventory.items() if gpu['uuid'].startswith(token)]
                if len(matches) != 1:
                    raise ValueError('Ambiguous/unavailable CUDA_VISIBLE_DEVICES UUID.')
                allowed.add(matches[0])
            else:
                raise ValueError('CUDA visibility is disabled or unsupported (MIG is not supported).')
    if not set(ids) <= allowed:
        raise ValueError(f'Selected physical GPUs are hidden by CUDA_VISIBLE_DEVICES: allowed={sorted(allowed)}')
    return [dict(index=i, **inventory[i]) for i in ids]


def validate_capacity(devices, minimum, utilization):
    if minimum < 0 or not 0 <= utilization <= 100:
        raise ValueError('Invalid memory/utilization budget.')
    for gpu in devices:
        if gpu['free_mib'] < minimum or gpu['utilization'] > utilization:
            raise ValueError(f"GPU {gpu['index']} capacity/busy check failed: free={gpu['free_mib']} MiB, "
                             f"utilization={gpu['utilization']}%; need {minimum} MiB and <= {utilization}%.")


@contextmanager
def worker_fence(directory):
    """Acquire exclusively before inspecting state; share only with owned children."""
    with (Path(directory) / '.workers.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ResumeError('Workers from an earlier launcher are still alive; resume after they exit.') from exc
        yield stream


def child_guard(parent_pid, death_signal=signal.SIGTERM):
    # Linux-specific by design, like Habitat GPU deployment and flock.
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(1, death_signal, 0, 0, 0) != 0:
        raise OSError('Could not install parent-death signal.')
    if os.getppid() != parent_pid:
        raise RuntimeError('Coordinator exited before worker initialization.')


def worker_main(args, evaluator_factory=None):
    child_guard(args.coordinator_pid)
    connection = Connection(args.scheduler_fd)
    # The inherited fence FD must remain open for the entire worker lifetime.
    os.fstat(args.fence_fd)
    evaluator = None
    try:
        from runtime.optimizations import apply_runtime
        runtime = apply_runtime()
        connection.send({'kind': 'ready', 'runtime': runtime})
        while True:
            message = connection.recv()
            if message is None:
                return 0
            index, item = message
            if evaluator is None:
                if evaluator_factory is None:
                    from objnav_benchmark import EpisodeEvaluator
                    evaluator_factory = EpisodeEvaluator
                evaluator = evaluator_factory(args)
            result = evaluator.evaluate(index, item)
            connection.send({'kind': 'result', 'index': index, 'record': result})
    except BaseException as exc:
        # The coordinator may SIGTERM this worker as soon as it receives error.
        # Preserve the original traceback in the private log before notifying it.
        try:
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
        except (OSError, ValueError):
            pass
        try:
            connection.send({'kind': 'error', 'error_type': type(exc).__name__})
        except (OSError, EOFError):
            pass
        raise
    finally:
        if evaluator is not None:
            evaluator.close()
        connection.close()


def worker_command(args, worker_id, channel_fd, fence_fd):
    command = [sys.executable, str(ROOT / 'objnav_benchmark.py'),
               '--config', args.config, '--episode-manifest', str(args.episode_manifest.resolve()),
               '--output-dir', str(args.output_dir.resolve()), '--elastic-worker',
               '--worker-id', str(worker_id), '--scheduler-fd', str(channel_fd),
               '--fence-fd', str(fence_fd), '--coordinator-pid', str(os.getpid()),
               '--mapper_resolution', str(args.mapper_resolution), '--path_resolution', str(args.path_resolution),
               '--path_scale', str(args.path_scale),
               '--visualization', visualization_mode(args)]
    return command


def coordinate(args, info, devices, fence, command_factory=None, service_factory=None, *, completed=None):
    """Coordinate under both locks, reusing the launcher's validated episode records."""
    command_factory = worker_command if command_factory is None else command_factory
    directory = args.output_dir.resolve()
    complete = (completed_episodes(directory, info['settings'], info['run_id'])
                if completed is None else completed)
    manifest = info['settings']['manifest']
    remaining = deque(i for i in range(len(manifest['episodes'])) if i not in complete)
    shared = info['settings']['mode'] == 'shared'
    by_index = {d['index']: d for d in devices}
    worker_devices = [by_index[i] for i in args.shared_topology['nav']] if shared else devices
    copies = ({kind: len(args.shared_topology[kind]) for kind in ('glee', 'flashworld')}
              if shared else dict(glee=min(len(devices), len(remaining)), flashworld=min(len(devices), len(remaining))))
    attempt_id = uuid4().hex
    log_level = getattr(args, 'log_level', 'normal')
    progress_every = getattr(args, 'progress_every', 25)
    from runtime.optimizations import apply_runtime
    cpu_runtime = apply_runtime(role='coordinator')
    attempt = dict(cpu_runtime=cpu_runtime, attempt_id=attempt_id, mode=info['settings']['mode'], gpus=[d['index'] for d in devices],
                   devices=devices, nav_workers=len(worker_devices), model_copies=copies,
                   model_copies_note=('Persistent services; load_count in services confirms each initialization.' if shared
                                      else 'Configured maximum; FlashWorld loads lazily.'),
                   start_time=time.time(), end_time=None, wall_seconds=None, pid=os.getpid(),
                   host=socket.gethostname(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                   worker_timeout_seconds=args.worker_timeout,
                   execution_environment={k: os.getenv(k, '') for k in ('NAV_WORKER_CPUSET', 'NAV_TORCH_THREADS',
                       'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
                   completed_before=len(complete), completed_after=None, workers=[], status='running', failures=[])
    if shared:
        attempt.update(topology=args.shared_topology, services=[],
                       group_count=len(args.shared_topology['groups']),
                       workers_per_group=[len(g['nav']) for g in args.shared_topology['groups']])
    info['attempts'].append(attempt)
    info_path = directory / 'run_info.json'
    write_json_atomic(info, info_path)
    save_progress(directory, complete, len(manifest['episodes']), 'running')
    if log_level != 'quiet':
        print(f"[eval] start mode={attempt['mode']} gpus={attempt['gpus']} "
              f"workers={len(worker_devices)} groups={attempt.get('group_count', 1)} "
              f"viz={visualization_mode(args)}", flush=True)
        print(f"[eval] run={info['run_id']} attempt={attempt_id} "
              f"resume={args.resume} completed={len(complete)}/{len(manifest['episodes'])} "
              f"output={directory}", flush=True)
    workers, connections, streams, assigned, activity = [], [], [], {}, {}
    services = None
    started = time.monotonic()

    def dispatch(worker):
        if remaining:
            index = remaining.popleft()
            assigned[worker] = index
            activity[worker] = time.monotonic()
            connections[worker].send((index, manifest['episodes'][index]))
        else:
            assigned.pop(worker, None)
            # Cleanup and interpreter teardown get their own worker deadline.
            activity[worker] = time.monotonic()
            connections[worker].send(None)

    try:
        if not remaining:
            if shared:
                from shared_inference.service import ServicePool
                ServicePool(args, info, attempt, devices, fence)._clean_ipc()
            attempt['status'] = 'complete'
            attempt['model_copies'] = dict(glee=0, flashworld=0)
            return 0
        if shared:
            if service_factory is None:
                from shared_inference.service import ServicePool
                service_factory = ServicePool
            services = service_factory(args, info, attempt, devices, fence)
            services.start()
            write_json_atomic(info, info_path)
        # Inherited open-file description survives launcher SIGKILL until all workers exit.
        fcntl.flock(fence, fcntl.LOCK_SH)
        for worker, gpu in enumerate(worker_devices[:len(remaining)]):
            worker_dir = directory / 'attempts' / attempt_id / f'worker_{worker}'
            worker_dir.mkdir(parents=True, mode=0o700)
            stream = (worker_dir / 'worker.log').open('a')
            streams.append(stream)
            parent_socket, child_socket = socket.socketpair()
            parent = Connection(parent_socket.detach())
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'], PYTHONUNBUFFERED='1',
                       NAV_OUTPUT_DIR=str(directory), NAV_RUN_NAME=str(worker_dir.relative_to(directory)),
                       NAV_WORKER_RANK=str(worker), NAV_WORKER_COUNT=str(len(worker_devices)),
                       NAV_REQUEST_LOCAL_RNG='1', NAV_GLOBAL_EVAL_SEED=str(manifest['seed']),
                       NAV_MODEL_BACKEND='shared' if shared else 'local',
                       NAV_LOG_LEVEL=log_level)
            if shared:
                env['NAV_SHARED_CONFIG'] = str(services.path)
                env['NAV_SHARED_GROUP'] = str(args.shared_topology['worker_groups'][worker])
            else:
                env.pop('NAV_SHARED_CONFIG', None)
                env.pop('NAV_SHARED_GROUP', None)
            try:
                process = subprocess.Popen(command_factory(args, worker, child_socket.fileno(), fence.fileno()),
                                           cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                           pass_fds=(child_socket.fileno(), fence.fileno()), start_new_session=True)
            except BaseException:
                parent.close()
                raise
            finally:
                child_socket.close()
            workers.append(process)
            connections.append(parent)
            activity[worker] = time.monotonic()
            attempt['workers'].append(dict(worker_id=worker, gpu=gpu['index'], pid=process.pid,
                                           start_time=time.time(), end_time=None, returncode=None))
            if shared:
                attempt['workers'][-1]['group_id'] = args.shared_topology['worker_groups'][worker]
            write_json_atomic(info, info_path)
        active = set(range(len(workers)))
        connected = set(active)
        ready_seen = set()
        while active:
            if services is not None:
                services.check()
            # IPC closes before Python/CUDA teardown finishes. Keep monitoring
            # the process after EOF without repeatedly polling the closed pipe.
            readable = wait([connections[w] for w in connected], timeout=.2) if connected else []
            if not connected:
                time.sleep(.05)
            for connection in readable:
                worker = connections.index(connection)
                try:
                    message = connection.recv()
                except EOFError:
                    if worker in assigned or worker not in ready_seen:
                        raise RuntimeError(f'Worker {worker} disconnected with unfinished work.')
                    connected.remove(worker)
                    continue
                if message['kind'] == 'ready':
                    if worker in ready_seen:
                        raise RuntimeError('Duplicate worker ready.')
                    ready_seen.add(worker)
                    attempt['workers'][worker]['runtime'] = message['runtime']
                    write_json_atomic(info, info_path)
                    dispatch(worker)
                elif message['kind'] == 'result':
                    index = assigned.get(worker)
                    if index is None or message['index'] != index:
                        raise ResumeError('Worker returned unassigned episode.')
                    record = dict(message['record'], mode=info['settings']['mode'],
                                  run_id=info['run_id'], attempt_id=attempt_id, worker_id=worker,
                                  gpu=worker_devices[worker]['index'])
                    if shared:
                        record['group_id'] = args.shared_topology['worker_groups'][worker]
                    validate_episode_result(record)
                    metric, item = record['metrics'], manifest['episodes'][index]
                    if metric['episode_index'] != index or any(metric[k] != item[k] for k in ('scene_id', 'episode_id')):
                        raise ResumeError('Worker returned wrong canonical episode identity.')
                    path = directory / 'episodes' / f'{index:06d}.json'
                    if path.exists() or index in complete:
                        raise ResumeError('Refusing to overwrite an existing episode commit.')
                    write_json_atomic(record, path)
                    complete[index] = record
                    dispatch(worker)
                    delta = len(complete) - attempt['completed_before']
                    if log_level == 'verbose':
                        print(f"[episode] index={index} worker={worker} "
                              f"SR={metric['success']:.0f} SPL={metric['spl']:.3f} "
                              f"DTG={metric['distance_to_goal']:.2f}m "
                              f"steps={record['steps']} termination={record['termination']}", flush=True)
                    if delta % progress_every == 0 or len(complete) == len(manifest['episodes']):
                        interim = save_progress(directory, complete, len(manifest['episodes']), 'running')
                        if log_level != 'quiet':
                            print(format_progress(interim), flush=True)
                else:
                    raise RuntimeError(f"Worker {worker} failure: {message.get('error_type', 'protocol')}; see its private log.")
            for worker in list(active):
                code = workers[worker].poll()
                if code is not None:
                    if code != 0:
                        phase = 'shutdown' if worker in ready_seen and worker not in assigned else 'startup/episode'
                        raise RuntimeError(f'Worker {worker} exited {code} during {phase}.')
                    if worker not in connected:
                        active.remove(worker)
                        continue
                if time.monotonic() - activity[worker] > args.worker_timeout:
                    raise TimeoutError(f'Worker {worker} exceeded startup/episode/shutdown deadline.')
        if services is not None:
            services.check()
        attempt['status'] = 'complete'
        return 0
    except BaseException as exc:
        attempt['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        attempt['failures'].append(dict(error_type=type(exc).__name__, reason=str(exc), in_flight=dict(assigned)))
        raise
    finally:
        for process in workers:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 5
        for process in workers:
            try:
                process.wait(timeout=max(.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for entry, process in zip(attempt['workers'], workers):
            entry.update(returncode=process.returncode, end_time=time.time())
        for connection in connections:
            connection.close()
        for stream in streams:
            stream.close()
        shutdown_error = None
        if services is not None:
            try:
                services.close(graceful=attempt['status'] == 'complete')
            except BaseException as exc:
                shutdown_error = exc
                attempt['status'] = 'failed'
                attempt['failures'].append(dict(error_type=type(exc).__name__, reason=str(exc)))
        remaining.extend(assigned.values())
        assigned.clear()
        elapsed = time.monotonic() - started
        attempt.update(end_time=time.time(), wall_seconds=elapsed, completed_after=len(complete),
                       completed_new=len(complete)-attempt['completed_before'], remaining=len(manifest['episodes'])-len(complete),
                       episodes_per_hour=(len(complete)-attempt['completed_before'])*3600/elapsed)
        write_json_atomic(info, info_path)
        final_progress = save_progress(directory, complete, len(manifest['episodes']), attempt['status'])
        if log_level != 'quiet':
            print(f"[eval] finish status={attempt['status']} "
                  f"completed={len(complete)}/{len(manifest['episodes'])} "
                  f"new={attempt['completed_new']} elapsed={elapsed:.1f}s "
                  f"rate={attempt['episodes_per_hour']:.1f}ep/h", flush=True)
            print(format_progress(final_progress), flush=True)
            print(f"[eval] per-episode records: {directory / 'episodes'}", flush=True)
            print(f"[eval] final metrics: python merge_eval_results.py --output-dir {directory}", flush=True)
        if shutdown_error is not None:
            raise shutdown_error
