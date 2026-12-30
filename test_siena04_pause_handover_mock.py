"""Linux-only process experiment, not a production scheduler or handover protocol.

Workers use test-controlled files and have a finite lifetime; no real jobs or
remote hosts are touched. /proc exit codes are observations while the original
parent is alive, not durable proof suitable for recovering arbitrary jobs.
"""

import fcntl
import json
import os
import select
import shutil
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPT = str(Path(__file__).resolve())
PRESERVED_FIXTURES = []


def cleanup_preserved_fixtures():
    """Remove preserved directories only after their monitor reports EOF."""
    for fd, root in PRESERVED_FIXTURES[:]:
        readable, _, _ = select.select([fd], [], [], 0)
        if readable and os.read(fd, 1) == b'':
            shutil.rmtree(root)
            os.close(fd)
            PRESERVED_FIXTURES.remove((fd, root))


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.01)
    raise TimeoutError('condition not reached')


def proc(pid):
    try:
        path = Path('/proc') / str(pid)
        text = (path / 'stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return {'state': fields[0], 'ppid': int(fields[1]),
                'start': int(fields[19]), 'uid': path.stat().st_uid,
                'exit_status': int(fields[49])}
    except FileNotFoundError:
        return None


def events(root):
    path = root / 'events.jsonl'
    if not path.exists():
        return []
    # A writer can be interrupted between write and newline.
    return [json.loads(line) for line in path.read_text().splitlines() if line.endswith('}')]


def record(root, **event):
    with (root / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(event) + '\n')
        stream.flush()


def worker(root, job, code):
    directory = root / job
    print('started', job, flush=True)
    (directory / 'ready').touch()
    try:
        wait_for(lambda: (directory / 'release').exists(), timeout=12)
    except TimeoutError:
        return 124
    # Even a failed job can leave plausible output; exit status matters.
    (directory / 'output').write_text('result:' + job)
    print('finished', job, code, flush=True)
    return code


def spawn_worker(root, job, code):
    directory = root / job
    directory.mkdir()
    lifetime_fd = int(os.environ['MOCK_LIFETIME_FD'])
    with (directory / 'log').open('w') as log:
        child = subprocess.Popen([sys.executable, SCRIPT, 'worker', str(root), job, str(code)],
                                 cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True, pass_fds=(lifetime_fd,))
    if (root / 'pause-before-record').exists():
        wait_for(lambda: (root / 'allow-record').exists(), timeout=12)
    identity = proc(child.pid)
    record(root, event='running', job=job, pid=child.pid, start=identity['start'])
    return child


def coordinator(root):
    with (root / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 73
        children = {job: spawn_worker(root, job, code)
                    for job, code in [('one', 0), ('two', 7)]}
        pending = [('three', 0)]
        while children:
            for job, child in list(children.items()):
                status = child.poll()
                if status is not None:
                    record(root, event='complete', job=job, status=status)
                    del children[job]
                    if pending:
                        next_job, code = pending.pop(0)
                        children[next_job] = spawn_worker(root, next_job, code)
            time.sleep(0.01)
    return 0


def replacement(root):
    with (root / 'lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 73
        observations = json.loads((root / 'observations.json').read_text())
        # Never overlap a recorded worker that still has the same identity.
        for item in observations:
            current = proc(item['pid'])
            if current and current['start'] == item['start'] and current['state'] != 'Z':
                return 74
        for item in observations:
            output = root / item['job'] / 'output'
            valid = (item['status'] == 0 and output.exists()
                     and output.read_text() == 'result:' + item['job'])
            record(root, event='recovered' if valid else 'rejected', job=item['job'])
        child = spawn_worker(root, 'replacement', 0)
        (root / 'replacement' / 'release').touch()
        status = child.wait(timeout=8)
        record(root, event='complete', job='replacement', status=status)
        return status


@unittest.skipUnless(sys.platform.startswith('linux') and Path('/proc/self/stat').exists(),
                     'requires Linux /proc and flock semantics')
class PauseHandoverMockTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.descendants_exited = False
        self.addCleanup(self.clean_directory)
        self.children = []
        self.lifetime_read, self.lifetime_write = os.pipe()
        self.addCleanup(self.clean_children)

    def clean_directory(self):
        if self.descendants_exited:
            shutil.rmtree(self.root)

    def launch(self, mode):
        log = (self.root / (mode + '-process.log')).open('a')
        try:
            child = subprocess.Popen([sys.executable, SCRIPT, mode, str(self.root)],
                                     cwd=self.root, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(self.lifetime_write,),
                                     env={**os.environ, 'MOCK_LIFETIME_FD': str(self.lifetime_write)})
        finally:
            log.close()
        self.children.append(child)
        return child

    def clean_children(self):
        if self.lifetime_read is None:
            return
        errors = []
        try:
            # Direct children are the only processes ever signalled. A stopped
            # spawner cannot create another worker while directories are scanned.
            for child in self.children:
                if child.poll() is None:
                    child.send_signal(signal.SIGSTOP)
            for child in self.children:
                if child.poll() is None:
                    wait_for(lambda: child.poll() is not None or
                             ((info := proc(child.pid)) is not None and info['state'] == 'T'))
            for directory in self.root.iterdir():
                if directory.is_dir():
                    (directory / 'release').touch()
        except Exception as exc:
            errors.append(f'stop/release: {exc!r}')
        finally:
            # Continue through every direct child even if an earlier operation fails.
            for child in self.children:
                try:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=8)
                except Exception as exc:
                    errors.append(f'kill/reap {child.pid}: {exc!r}')
            try:
                # Also release directories created before an unrecorded spawn.
                for directory in self.root.iterdir():
                    if directory.is_dir():
                        (directory / 'release').touch()
            except Exception as exc:
                errors.append(f'final release: {exc!r}')
            os.close(self.lifetime_write)
            self.lifetime_write = None
            try:
                # EOF proves all inherited writers closed, not that arbitrary
                # processes without the descriptor have exited.
                readable, _, _ = select.select([self.lifetime_read], [], [], 15)
                self.descendants_exited = bool(readable and os.read(self.lifetime_read, 1) == b'')
            except OSError as exc:
                errors.append(f'monitor: {exc!r}')
            if self.descendants_exited:
                os.close(self.lifetime_read)
            else:
                PRESERVED_FIXTURES.append((self.lifetime_read, self.root))
                errors.append(f'mock descendants may still run; preserved {self.root} '
                              f'and monitor fd {self.lifetime_read}')
            self.lifetime_read = None
        if errors:
            self.fail('; '.join(errors))

    def started(self, count):
        return wait_for(lambda: (items if len(items := [e for e in events(self.root)
                                                        if e['event'] == 'running']) >= count else None))

    def ready(self, jobs):
        wait_for(lambda: all((self.root / job / 'ready').exists() for job in jobs))

    def test_paused_workers_finish_and_replacement_recovers(self):
        coordinator_process = self.launch('coordinator')
        items = self.started(2)
        self.ready(['one', 'two'])
        for item in items:
            info = proc(item['pid'])
            self.assertEqual((info['ppid'], info['start'], info['uid']),
                             (coordinator_process.pid, item['start'], os.getuid()))
            self.assertEqual(os.getsid(item['pid']), item['pid'])
            self.assertNotEqual(info['state'], 'Z')
        coordinator_process.send_signal(signal.SIGSTOP)
        wait_for(lambda: proc(coordinator_process.pid)['state'] == 'T')
        collision = self.launch('coordinator')
        self.assertEqual(collision.wait(timeout=8), 73)
        for item in items:
            (self.root / item['job'] / 'release').touch()
        observations = []
        for item in items:
            info = wait_for(lambda: (p if (p := proc(item['pid'])) and p['state'] == 'Z' else None))
            self.assertEqual((info['ppid'], info['start'], info['uid']),
                             (coordinator_process.pid, item['start'], os.getuid()))
            self.assertTrue(os.WIFEXITED(info['exit_status']))
            observations.append({**item, 'status': os.WEXITSTATUS(info['exit_status'])})
        self.assertEqual([x['status'] for x in observations], [0, 7])
        self.assertEqual(len(events(self.root)), 2)
        self.assertFalse((self.root / 'three').exists())
        self.assertEqual(proc(coordinator_process.pid)['state'], 'T')
        (self.root / 'observations.json').write_text(json.dumps(observations))
        coordinator_process.kill()
        self.assertEqual(coordinator_process.wait(timeout=8), -signal.SIGKILL)
        replacement_process = self.launch('replacement')
        self.assertEqual(replacement_process.wait(timeout=8), 0)
        self.assertEqual([(e['event'], e['job']) for e in events(self.root)[2:]],
                         [('recovered', 'one'), ('rejected', 'two'),
                          ('running', 'replacement'), ('complete', 'replacement')])
        self.assertEqual((self.root / 'replacement' / 'output').read_text(), 'result:replacement')
        self.assertIn('finished replacement 0', (self.root / 'replacement' / 'log').read_text())

    def test_cleanup_waits_for_unrecorded_worker(self):
        (self.root / 'pause-before-record').touch()
        child = self.launch('coordinator')
        self.ready(['one'])
        self.assertEqual(events(self.root), [])
        self.clean_children()
        self.assertIsNotNone(child.returncode)
        self.assertTrue((self.root / 'one' / 'output').exists())

    def test_cleanup_reaps_coordinator_when_release_scan_fails(self):
        child = self.launch('coordinator')
        self.started(2)
        self.ready(['one', 'two'])
        original = Path.iterdir
        calls = 0

        def fail_once(path):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError('injected scan failure')
            return original(path)

        with patch.object(Path, 'iterdir', fail_once):
            with self.assertRaisesRegex(AssertionError, 'injected scan failure'):
                self.clean_children()
        self.assertIsNotNone(child.returncode)
        self.assertTrue((self.root / 'one' / 'output').exists())
        self.assertTrue((self.root / 'two' / 'output').exists())

    def test_running_coordinator_immediately_fills_vacancy(self):
        child = self.launch('coordinator')
        self.started(2)
        self.ready(['one', 'two'])
        (self.root / 'one' / 'release').touch()
        self.started(3)
        self.ready(['three'])
        items = events(self.root)
        self.assertEqual([(e['event'], e['job']) for e in items[:4]],
                         [('running', 'one'), ('running', 'two'), ('complete', 'one'), ('running', 'three')])
        self.assertEqual(items[2]['status'], 0)
        for job in ('two', 'three'):
            (self.root / job / 'release').touch()
        self.assertEqual(child.wait(timeout=8), 0)
        self.assertEqual({e['job']: e['status'] for e in events(self.root) if e['event'] == 'complete'},
                         {'one': 0, 'two': 7, 'three': 0})

    def test_early_death_does_not_make_live_workers_safe_to_replace(self):
        child = self.launch('coordinator')
        items = self.started(2)
        self.ready(['one', 'two'])
        (self.root / 'observations.json').write_text(json.dumps(
            [{**item, 'status': None} for item in items]))
        child.kill()
        self.assertEqual(child.wait(timeout=8), -signal.SIGKILL)
        replacement_process = self.launch('replacement')
        self.assertEqual(replacement_process.wait(timeout=8), 74)
        self.assertFalse((self.root / 'replacement').exists())
        for item in items:
            info = proc(item['pid'])
            self.assertEqual(info['start'], item['start'])
            self.assertNotEqual(info['state'], 'Z')


class CleanupFailureTest(unittest.TestCase):
    def test_monitor_timeout_preserves_directory_and_handle_until_eof(self):
        fixture = PauseHandoverMockTest('test_cleanup_waits_for_unrecorded_worker')
        fixture.setUp()
        child = subprocess.Popen(
            [sys.executable, '-c',
             "import pathlib,sys,time; p=pathlib.Path(sys.argv[1]); "
             "(p/'ready').touch(); "
             "exec(\"while not (p/'finish').exists():\\n time.sleep(.01)\")",
             str(fixture.root)], pass_fds=(fixture.lifetime_write,))
        try:
            wait_for(lambda: (fixture.root / 'ready').exists())
            real_select = select.select
            with patch(__name__ + '.select.select',
                       side_effect=lambda r, w, x, timeout: real_select(r, w, x, 0)):
                with self.assertRaisesRegex(AssertionError, 'preserved'):
                    fixture.clean_children()
            fixture.doCleanups()
            self.assertTrue(fixture.root.exists())
            fd, root = PRESERVED_FIXTURES[-1]
            self.assertEqual(root, fixture.root)
            os.fstat(fd)
            cleanup_preserved_fixtures()
            self.assertTrue(root.exists())
            (root / 'finish').touch()
            self.assertEqual(child.wait(timeout=8), 0)
            cleanup_preserved_fixtures()
            self.assertFalse(root.exists())
            self.assertNotIn((fd, root), PRESERVED_FIXTURES)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=8)
            if fixture.lifetime_read is not None:
                fixture.doCleanups()
            cleanup_preserved_fixtures()

    def test_stop_timeout_still_kills_and_reaps_direct_child(self):
        fixture = PauseHandoverMockTest('test_cleanup_waits_for_unrecorded_worker')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                                 pass_fds=(fixture.lifetime_write,))
        fixture.children.append(child)
        with patch(__name__ + '.wait_for', side_effect=TimeoutError('injected stop timeout')):
            with self.assertRaisesRegex(AssertionError, 'injected stop timeout'):
                fixture.clean_children()
        self.assertIsNotNone(child.returncode)



if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('coordinator', 'worker', 'replacement'):
        mode, root, *args = sys.argv[1:]
        if mode == 'worker':
            sys.exit(worker(Path(root), args[0], int(args[1])))
        sys.exit({'coordinator': coordinator, 'replacement': replacement}[mode](Path(root)))
    unittest.main()
