"""Explicit resource placement; model semantics do not depend on replica count."""
import json
import math
import os
from pathlib import Path


def topology(args, devices):
    from runtime.scheduler import parse_gpus
    pool = {d['index'] for d in devices}
    roles = {}
    for kind in ('glee', 'flashworld', 'nav'):
        value = getattr(args, kind + '_gpus')
        if value is None:
            raise ValueError('Shared mode requires --glee-gpus, --flashworld-gpus and --nav-gpus.')
        roles[kind] = parse_gpus(value)
        if not set(roles[kind]) <= pool:
            raise ValueError('Every role GPU must belong to --gpus.')
    if set().union(*map(set, roles.values())) != pool:
        raise ValueError('Every selected GPU must have a role.')
    groups = args.groups
    if groups < 1 or len(devices) % groups:
        raise ValueError('--groups must divide the selected GPU count into nonempty groups.')
    width = len(devices) // groups
    result = dict(glee=[], flashworld=[], nav=[], groups=[], worker_groups=[])
    for group_id in range(groups):
        ids = [d['index'] for d in devices[group_id * width:(group_id + 1) * width]]
        group = dict(group_id=group_id, gpus=ids)
        for kind, selected in roles.items():
            assigned = [gpu for gpu in selected if gpu in ids]
            if not assigned:
                raise ValueError(f'Group {group_id} requires at least one {kind} GPU.')
            count = getattr(args, 'nav_workers' if kind == 'nav' else kind + '_replicas')
            count = len(assigned) if count is None else count
            if count < len(assigned):
                raise ValueError(f'{kind} count per group must cover every selected role GPU.')
            group[kind] = [assigned[i % len(assigned)] for i in range(count)]
            if kind != 'nav':
                result[kind].extend(group[kind])
        result['groups'].append(group)
    # Interleave groups so a short pending tail can still use both groups.
    for slot in range(max(len(g['nav']) for g in result['groups'])):
        for group in result['groups']:
            if slot < len(group['nav']):
                result['nav'].append(group['nav'][slot])
                result['worker_groups'].append(group['group_id'])
    for name in ('service_start_timeout', 'service_timeout', 'queue_timeout', 'io_timeout'):
        value = getattr(args, name)
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f'{name} must be finite and positive.')
    if args.max_shm_mib < 1:
        raise ValueError('--max-shm-mib must be positive.')
    return result


def load_config():
    path = os.environ.get('NAV_SHARED_CONFIG')
    if not path or not Path(path).is_absolute():
        raise ValueError('Shared worker requires a coordinator-provided configuration.')
    config = json.loads(Path(path).read_text())
    from runtime.episode_io import validate_run_id
    validate_run_id(config['run_id'])
    validate_run_id(config['attempt_id'])
    if not config['services'] or any(e['run_id'] != config['run_id'] for e in config['services']):
        raise ValueError('Invalid service run identity.')
    selected = os.environ.get('NAV_SHARED_GROUP')
    if selected is None and len(config['groups']) != 1:
        raise ValueError('Grouped shared worker requires NAV_SHARED_GROUP.')
    group_id = int(selected) if selected is not None else 0
    if group_id not in [g['group_id'] for g in config['groups']]:
        raise ValueError('Unknown shared inference group.')
    config['services'] = [e for e in config['services'] if e['group_id'] == group_id]
    if {e['kind'] for e in config['services']} != {'glee', 'flashworld'}:
        raise ValueError('Shared group must have GLEE and FlashWorld services.')
    config['group_id'] = group_id
    config['ipc_dir'] = str(Path(config['ipc_dir']) / f'group_{group_id}')
    return config
