"""Separate siena04 handover; never resume or signal the stopped coordinator.

Supply trusted coordinator PID/start ticks and exactly two TASK:PID:START:GPU
observations. The original queue log must corroborate them. Always exclude every
siena09-delegated task; those results require independent later reconciliation.

SIGINT/SIGTERM or a `drain` file in the handover directory drains active work.
Restart uses the same arguments and journal. Detached wrappers record their
identity and durable exit status. Missing or inconsistent evidence requires
manual reconciliation; outputs are never moved or overwritten. A launch intent
without a wrapper identity is ambiguous, including after a crash before spawn.
A stop-state check
cannot atomically prevent an operator from resuming the original coordinator
between the check and a launch. External exclusivity is mandatory: prevent all
resumes or restarts of that coordinator and prevent any other owner using the
run root or GPUs for the entire handover. This is not enforced by this script.

Current inputs, source and weights are verified and recorded; their equivalence
to the original coordinator's inputs is an operational assumption, not proven
by its preflight log. Do not deploy before independent safety review.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid

import verify_biomassters_batch4_setup as setup

import run_biomassters_matched_batch4_dag as dag

DELEGATED = {'teacher-march-terramind-random10_10', 'teacher-year-ssl4eo-full',
             'teacher-year-resnet50-full'}


def proc(pid):
    path = Path('/proc') / str(pid)
    text = (path / 'stat').read_text()
    fields = text[text.rfind(')') + 2:].split()
    return {'state': fields[0], 'ppid': int(fields[1]), 'pgrp': int(fields[2]),
            'session': int(fields[3]), 'start': int(fields[19]), 'exit': int(fields[49]),
            'uid': path.stat().st_uid}


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def current_provenance():
    project, pangaea = dag.PROJECT, dag.PANGAEA
    manifest = project / 'manifests/biomassters_batch4_siena04_inputs.json'
    expected = json.loads(manifest.read_text())
    setup.verify_hashes(project, expected)
    for name in expected:
        if name.endswith('ready.json'):
            setup.verify_ready(project / name)
    setup.verify_sources(project, pangaea)
    for name, digest in setup.WEIGHTS.items():
        path = (pangaea if name.startswith('pretrained_models/') else project) / name
        if path.is_symlink() or not path.is_file() or setup.sha256(path) != digest:
            raise ValueError(f'Weight checksum mismatch: {path}')
    git = lambda *args: subprocess.check_output(['git', '-C', str(project), *args], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Project checkout has tracked modifications')
    source_diff = subprocess.check_output(['git', '-C', str(pangaea), 'diff', '--binary', 'HEAD'])
    return {'project_commit': git('rev-parse', 'HEAD'), 'pangaea_commit': setup.COMMIT,
            'pangaea_tracked_diff_sha256': hashlib.sha256(source_diff).hexdigest(),
            'manifest_sha256': setup.sha256(manifest),
            'verifier_sha256': setup.sha256(Path(setup.__file__)),
            'weights': dict(setup.WEIGHTS),
            'assumption': 'Current verified inputs, tracked source and weights match the original coordinator and remain unchanged; historical equivalence and untracked source are not proven.'}


def owned_wrapper(attempt, command):
    """Independent session survives controller death and commits exit evidence."""
    identity = {'pid': os.getpid(), 'start': proc(os.getpid())['start']}
    atomic_json(attempt / 'start.json', identity)
    while not (attempt / 'go.json').exists():
        if (attempt / 'cancel').exists():
            atomic_json(attempt / 'exit.json', {**identity, 'exit_code': -1, 'error': 'launch cancelled'})
            return
        time.sleep(1)
    if json.loads((attempt / 'go.json').read_text()) != identity:
        raise RuntimeError('Launch authorization identity mismatch')
    try:
        code = subprocess.call(command)
        result = {**identity, 'exit_code': code}
    except BaseException as exc:
        result = {**identity, 'exit_code': -1, 'error': repr(exc)}
    atomic_json(attempt / 'exit.json', result)


def owned_status(attempt, record):
    start_path, exit_path = attempt / 'start.json', attempt / 'exit.json'
    if not start_path.is_file():
        raise RuntimeError(f'Ambiguous owned launch: missing identity in {attempt}')
    identity = json.loads(start_path.read_text())
    if set(identity) != {'pid', 'start'} or any(type(identity[k]) is not int or identity[k] <= 0 for k in identity):
        raise RuntimeError('Invalid owned worker identity')
    if 'identity' in record and record['identity'] != identity:
        raise RuntimeError('Owned worker identity differs from journal')
    go_path = attempt / 'go.json'
    if go_path.exists() and json.loads(go_path.read_text()) != identity:
        raise RuntimeError('Owned launch authorization identity mismatch')
    def exit_status():
        if not exit_path.exists():
            return None
        result = json.loads(exit_path.read_text())
        if any(result.get(k) != identity[k] for k in identity) or type(result.get('exit_code')) is not int:
            raise RuntimeError('Invalid owned worker exit marker')
        if result['exit_code'] == 0 and not go_path.exists():
            raise RuntimeError('Successful owned exit without launch authorization')
        return result['exit_code']

    code = exit_status()
    if code is not None:
        return identity, code
    try:
        info = proc(identity['pid'])
    except FileNotFoundError as exc:
        code = exit_status()
        if code is not None:
            return identity, code
        raise RuntimeError('Owned worker disappeared without an exit marker') from exc
    if (info['start'] != identity['start'] or info['uid'] != os.getuid() or info['state'] == 'Z'
            or info['pgrp'] != identity['pid'] or info['session'] != identity['pid']):
        code = exit_status()
        if code is not None:
            return identity, code
        raise RuntimeError('Owned worker PID reused or exited without a marker')
    return identity, None


def coordinator(pid, start):
    info = proc(pid)
    if info['start'] != start or info['state'] != 'T' or info['uid'] != os.getuid():
        raise RuntimeError('Coordinator identity or stopped state changed')
    cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
    if not any(Path(os.fsdecode(arg)).name == 'run_biomassters_matched_batch4_dag.py' for arg in cmd):
        raise RuntimeError('Coordinator command does not match DAG')


def adopted_status(item, parent):
    info = proc(item['pid'])
    if (info['start'] != item['start'] or info['ppid'] != parent or
            info['pgrp'] != item['pid'] or info['session'] != item['pid'] or
            info['uid'] != os.getuid()):
        raise RuntimeError('Adopted worker identity changed')
    if info['state'] != 'Z':
        return None
    status = info['exit']
    if not os.WIFEXITED(status):
        raise RuntimeError('Adopted worker did not exit normally')
    return os.WEXITSTATUS(status)


def validate_observations(root, items, parent, tasks, done, excluded):
    if len(items) != 2 or len({x['id'] for x in items}) != 2 or len({x['pid'] for x in items}) != 2 or len({x['gpu'] for x in items}) != 2:
        raise ValueError('Exactly two distinct task IDs, PIDs and GPUs required')
    if any(x['id'] not in tasks or x['id'] in done or x['id'] in excluded or x['gpu'] < 0 for x in items):
        raise ValueError('Invalid, completed or excluded adopted task')
    children = (Path('/proc') / str(parent) / 'task' / str(parent) / 'children').read_text().split()
    if set(map(int, children)) != {x['pid'] for x in items}:
        raise ValueError('Coordinator children do not match supplied workers')
    log = (root / 'queue.log').read_text()
    for item in items:
        pattern = rf"\bSTART {re.escape(item['id'])} gpu={item['gpu']} pid={item['pid']}(?:\s|$)"
        if not re.search(pattern, log):
            raise ValueError('Worker not corroborated by original queue log')
        adopted_status(item, parent)


def execute(root, parent, start, items, excluded):
    stopping = [False]
    def stop(signum, frame):
        stopping[0] = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return execute_locked(root, parent, start, items, excluded, stopping)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def execute_locked(root, parent, start, items, excluded, stopping):
    if not root.is_absolute() or not root.is_dir() or root.is_symlink():
        raise ValueError('Root must be an existing absolute non-symlink directory')
    tasks = {t['id']: t for t in dag.build_plan(root)}
    if not DELEGATED <= excluded or not excluded <= tasks.keys():
        raise ValueError('Explicit exclusions must include all siena09 delegated task IDs')
    coordinator(parent, start)
    provenance = current_provenance()
    summary = json.loads((root / 'summary.json').read_text())
    if summary['root'] != str(root) or summary['plan_sha256'] != dag.plan_digest(list(tasks.values())):
        raise ValueError('Original summary root or plan mismatch')
    done = set(summary['completed'])
    if not done <= tasks.keys() or any(not set(tasks[x]['depends_on']) <= done for x in done):
        raise ValueError('Invalid original completed set')
    for task_id in done:
        dag.verify_task_output(tasks[task_id], root)
    validate_observations(root, items, parent, tasks, done, excluded)
    coordinator(parent, start)
    directory = root / 'siena04_handover'
    directory.mkdir(exist_ok=True)
    if directory.is_symlink():
        raise ValueError('Handover directory must not be a symlink')
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = directory / 'state.json'
        identity = {'root': str(root), 'plan': summary['plan_sha256'], 'parent': parent,
                    'parent_start': start, 'adopted': items, 'excluded': sorted(excluded),
                    'original_completed': sorted(done), 'provenance': provenance}
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['identity'] != identity:
                raise ValueError('Handover identity differs from journal')
            # A drained or failed run with no active owned wrappers can be restarted;
            # uncompleted tasks with existing partial outputs stay skipped and reported.
            for task_id in state['completed']:
                if task_id not in tasks or task_id in excluded:
                    raise ValueError('Invalid journal completion')
                dag.verify_task_output(tasks[task_id], root)
        else:
            state = {'identity': identity, 'completed': [], 'owned': {}, 'status': 'running'}
            atomic_json(state_path, state)
        done.update(state['completed'])
        running = {x['gpu']: {'task': tasks[x['id']], 'adopted': x} for x in items if x['id'] not in done}
        for gpu, record in state['owned'].items():
            gpu = int(gpu)
            if gpu in running or gpu not in {x['gpu'] for x in items} or record['id'] not in tasks:
                raise RuntimeError('Invalid owned GPU or task in journal')
            if (record['id'] in done or record['id'] in excluded or
                    record['id'] in {item['task']['id'] for item in running.values()}):
                raise RuntimeError('Owned task is completed or excluded')
            attempt = directory / record['attempt']
            if attempt.parent != directory or not re.fullmatch(r'attempt-[0-9a-f]{32}', attempt.name):
                raise RuntimeError('Invalid owned attempt path')
            running[gpu] = {'task': tasks[record['id']], 'attempt': attempt, 'record': record}
        draining = stopping[0]
        failure = None
        env = os.environ.copy()
        env['PATH'] = str(dag.PANGAEA / '.venv/bin') + ':' + env.get('PATH', '')
        env['PYTHONPATH'] = str(dag.PANGAEA) + ':' + str(dag.PROJECT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        try:
            while True:
                try:
                    coordinator(parent, start)
                    parent_stopped = True
                except Exception as exc:
                    parent_stopped = False
                    failure = failure or repr(exc)
                    draining = True
                draining |= stopping[0] or (directory / 'drain').exists()
                for gpu, item in list(running.items()):
                    if draining and 'attempt' in item and not (item['attempt'] / 'go.json').exists():
                        (item['attempt'] / 'cancel').touch(exist_ok=True)
                    try:
                        if 'adopted' in item:
                            code = adopted_status(item['adopted'], parent)
                        else:
                            identity, code = owned_status(item['attempt'], item['record'])
                            if 'identity' not in item['record']:
                                item['record']['identity'] = identity
                                atomic_json(state_path, state)
                            if code is None and not (item['attempt'] / 'go.json').exists():
                                if draining or stopping[0] or (directory / 'drain').exists():
                                    draining = True
                                    (item['attempt'] / 'cancel').touch(exist_ok=True)
                                elif not (item['attempt'] / 'cancel').exists():
                                    coordinator(parent, start)
                                    if stopping[0] or (directory / 'drain').exists():
                                        draining = True
                                        (item['attempt'] / 'cancel').touch(exist_ok=True)
                                    else:
                                        atomic_json(item['attempt'] / 'go.json', identity)
                    except Exception as exc:
                        failure = failure or repr(exc)
                        draining = True
                        state.setdefault('unresolved', {})[str(gpu)] = repr(exc)
                        if 'attempt' in item and not (item['attempt'] / 'go.json').exists():
                            (item['attempt'] / 'cancel').touch(exist_ok=True)
                        if 'process' in item and item['process'].poll() is None:
                            continue
                        if 'log' in item:
                            item['log'].close()
                        del running[gpu]
                        continue
                    if code is None:
                        continue
                    try:
                        cancelled = ('attempt' in item and code == -1 and
                                     (item['attempt'] / 'cancel').exists() and
                                     not (item['attempt'] / 'go.json').exists())
                        if cancelled:
                            pass
                        elif not parent_stopped:
                            raise RuntimeError('Cannot verify completion while coordinator is not stopped')
                        elif code != 0:
                            raise RuntimeError(f"{item['task']['id']} exited {code}")
                        if not cancelled:
                            dag.verify_task_output(item['task'], root)
                            coordinator(parent, start)
                            done.add(item['task']['id'])
                            state['completed'].append(item['task']['id'])
                    except Exception as exc:
                        failure = failure or repr(exc)
                        draining = True
                    if 'adopted' not in item:
                        if 'process' in item:
                            item['process'].wait()
                            item['log'].close()
                        state['owned'].pop(str(gpu), None)
                    del running[gpu]
                    atomic_json(state_path, state)
                if not draining:
                    ready = sorted((t for t in tasks.values() if t['id'] not in done and t['id'] not in excluded
                                    and t['id'] not in {i['task']['id'] for i in running.values()}
                                    and set(t['depends_on']) <= done
                                    and not (Path(t['output']).exists() or Path(t['output']).is_symlink())),
                                   key=lambda t: (t['priority'], t['id']))
                    for gpu in sorted(x['gpu'] for x in items):
                        if gpu in running or not ready or draining or stopping[0] or (directory / 'drain').exists():
                            continue
                        task = ready.pop(0)
                        try:
                            coordinator(parent, start)
                            out = Path(task['output'])
                            if out.exists() or out.is_symlink():
                                continue
                            if not out.is_relative_to(root) or any(p.is_symlink() for p in (out, *out.parents) if p == root or p.is_relative_to(root)):
                                raise ValueError('Symlink in output path')
                            if task['action'] == 'teacher':
                                out.parent.mkdir(parents=True, exist_ok=True)
                            child_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu))
                            dag.warm_gpu(child_env)
                            coordinator(parent, start)
                            if draining or stopping[0] or (directory / 'drain').exists():
                                break
                            if out.exists() or out.is_symlink():
                                raise FileExistsError(out)
                            command = dag.task_command(task, root)
                            attempt = directory / ('attempt-' + uuid.uuid4().hex)
                            attempt.mkdir()
                            record = {'id': task['id'], 'attempt': attempt.name}
                            state['owned'][str(gpu)] = record
                            atomic_json(state_path, state)
                            log = (attempt / 'worker.log').open('xb')
                            try:
                                child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                                          '--owned-wrapper', str(attempt), json.dumps(command)],
                                                         stdout=log, stderr=subprocess.STDOUT,
                                                         cwd=str(dag.PANGAEA), env=child_env, start_new_session=True)
                            except BaseException:
                                log.close()
                                raise
                            running[gpu] = {'task': task, 'process': child, 'log': log,
                                            'attempt': attempt, 'record': record}
                            while not (attempt / 'start.json').exists():
                                if stopping[0] or (directory / 'drain').exists():
                                    draining = True
                                    (attempt / 'cancel').touch(exist_ok=True)
                                if child.poll() is not None and not (attempt / 'start.json').exists():
                                    raise RuntimeError('Owned wrapper exited before recording identity')
                                time.sleep(0.1)
                            identity, code = owned_status(attempt, record)
                            if identity['pid'] != child.pid or (code is not None and not (draining and code == -1)):
                                raise RuntimeError('Owned wrapper PID or initial state mismatch')
                            record['identity'] = identity
                            atomic_json(state_path, state)
                            coordinator(parent, start)
                            if draining or stopping[0] or (directory / 'drain').exists():
                                draining = True
                                (attempt / 'cancel').touch(exist_ok=True)
                                break
                            atomic_json(attempt / 'go.json', identity)
                            time.sleep(60)
                        except Exception as exc:
                            failure = failure or repr(exc)
                            draining = True
                            break
                if not running:
                    break
                time.sleep(2)
            pending = {t['id']: t for t in tasks.values() if t['id'] not in done and t['id'] not in excluded}
            state['blocked'] = {
                task_id: {'existing_output': Path(task['output']).exists() or Path(task['output']).is_symlink(),
                          'unmet_dependencies': sorted(set(task['depends_on']) - done)}
                for task_id, task in pending.items()
            }
            state['status'] = 'failed' if failure else ('drained' if draining else ('blocked' if pending else 'finished'))
            state['error'] = failure
            atomic_json(state_path, state)
            if failure:
                raise RuntimeError(failure)
        except BaseException as exc:
            state['status'] = 'failed'
            state['error'] = repr(exc)
            atomic_json(state_path, state)
            raise
        finally:
            # Observe every still-identifiable worker even when journal writes fail.
            for item in running.values():
                if 'attempt' in item and not (item['attempt'] / 'go.json').exists():
                    (item['attempt'] / 'cancel').touch(exist_ok=True)
            while running:
                for gpu, item in list(running.items()):
                    try:
                        if 'adopted' in item:
                            finished = adopted_status(item['adopted'], parent) is not None
                        elif 'process' in item:
                            finished = item['process'].poll() is not None
                        else:
                            finished = owned_status(item['attempt'], item['record'])[1] is not None
                    except Exception:
                        # Identity/exit ambiguity is left in the journal for manual reconciliation.
                        finished = True
                    if finished:
                        if 'log' in item:
                            item['log'].close()
                        del running[gpu]
                if running:
                    time.sleep(2)



def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--owned-wrapper':
        owned_wrapper(Path(sys.argv[2]), json.loads(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--coordinator-pid', type=int, required=True)
    parser.add_argument('--coordinator-start', type=int, required=True, help='Linux /proc start ticks')
    parser.add_argument('--worker', action='append', required=True, metavar='TASK:PID:START:GPU')
    parser.add_argument('--exclude', action='append', required=True, help='Repeat for every delegated task')
    args = parser.parse_args()
    items = []
    for value in args.worker:
        task, pid, start, gpu = value.split(':')
        items.append({'id': task, 'pid': int(pid), 'start': int(start), 'gpu': int(gpu)})
    execute(args.root, args.coordinator_pid, args.coordinator_start, items, set(args.exclude))


if __name__ == '__main__':
    main()
