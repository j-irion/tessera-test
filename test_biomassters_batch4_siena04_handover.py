"""Mock-only handover tests: no real /proc, jobs, GPU or run roots."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_biomassters_batch4_siena04_handover as h


class HandoverTest(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(h, 'current_provenance', return_value={'assumption': 'test'})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_adopted_identity_and_zombie_exit(self):
        item = {'pid': 12, 'start': 42}
        info = {'state': 'Z', 'ppid': 5, 'pgrp': 12, 'session': 12,
                'start': 42, 'exit': 0, 'uid': 100}
        with patch.object(h.os, 'getuid', return_value=100), patch.object(h, 'proc', return_value=info):
            self.assertEqual(h.adopted_status(item, 5), 0)
            info['exit'] = 7 << 8
            self.assertEqual(h.adopted_status(item, 5), 7)
            info['exit'] = 9
            with self.assertRaises(RuntimeError):
                h.adopted_status(item, 5)
            info['start'] = 43
            with self.assertRaises(RuntimeError):
                h.adopted_status(item, 5)

    def test_coordinator_rejects_resumed_or_reused_before_cmdline_read(self):
        for state, start in [('R', 1), ('T', 2)]:
            with patch.object(h, 'proc', return_value={'state': state, 'start': start, 'uid': 7}), \
                    patch.object(h.os, 'getuid', return_value=7), patch.object(Path, 'read_bytes', side_effect=AssertionError('real proc')):
                with self.assertRaises(RuntimeError):
                    h.coordinator(123, 1)

    def run_case(self, statuses, drain=False, existing=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ['a', 'b', 'c'] + sorted(h.DELEGATED)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0) for n in names]
            tasks[2]['depends_on'] = ['a']
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'digest', 'completed': []}))
            if drain:
                (root / 'siena04_handover').mkdir()
                (root / 'siena04_handover' / 'drain').touch()
            if existing:
                (root / 'c').mkdir()
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='digest'), \
                 patch.object(h.dag, 'verify_task_output') as verify, patch.object(h, 'coordinator'), \
                 patch.object(h, 'validate_observations'), patch.object(h, 'adopted_status', side_effect=statuses), \
                 patch.object(h.subprocess, 'Popen', side_effect=AssertionError('unexpected launch')) as popen, \
                 patch.object(h.time, 'sleep'), patch.object(h.os, 'kill', side_effect=AssertionError('signal')), \
                 patch.object(h.os, 'killpg', side_effect=AssertionError('signal')):
                if 7 in statuses:
                    with self.assertRaises(RuntimeError):
                        h.execute(root, 99, 1, items, h.DELEGATED)
                else:
                    h.execute(root, 99, 1, items, h.DELEGATED)
                state = json.loads((root / 'siena04_handover' / 'state.json').read_text())
                self.assertEqual(set(state['completed']), {'a'} if 7 in statuses else {'a', 'b'})
                self.assertEqual(verify.call_count, len(state['completed']))
                popen.assert_not_called()
                if not 7 in statuses:
                    self.assertEqual(state['status'], 'drained' if drain else 'blocked')
                    if existing:
                        self.assertTrue(state['blocked']['c']['existing_output'])
                    if drain:
                        # A stopped parent and the same journal can be rechecked without guessing.
                        h.execute(root, 99, 1, items, h.DELEGATED)

    def test_drain_waits_and_resume(self):
        self.run_case([None, 0, 0], drain=True)

    def test_nonzero_drains_without_launch(self):
        self.run_case([0, 7])

    def test_existing_and_excluded_never_launched(self):
        self.run_case([0, 0], existing=True)

    def test_duplicate_observations_rejected_without_proc(self):
        items = [dict(id='a', pid=10, start=1, gpu=0)] * 2
        with patch.object(Path, 'read_text', side_effect=AssertionError('real proc')):
            with self.assertRaises(ValueError):
                h.validate_observations(Path('/unused'), items, 123, {'a': {}}, set(), set())

    def test_ready_dependency_launches_on_freed_gpu_and_completes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', 'c', *sorted(h.DELEGATED)]]
            tasks[2]['depends_on'] = ['a']
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            from unittest.mock import Mock
            child = Mock(pid=555); child.poll.return_value = None
            def spawn(args, **kwargs):
                attempt = Path(args[3])
                (attempt / 'start.json').write_text(json.dumps({'pid': 555, 'start': 8}))
                return child
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output') as verify, patch.object(h.dag, 'warm_gpu'), \
                 patch.object(h.dag, 'task_command', return_value=['mock']), patch.object(h, 'coordinator'), \
                 patch.object(h, 'validate_observations'), patch.object(h, 'adopted_status', side_effect=[0, None, 0]), \
                 patch.object(h, 'owned_status', side_effect=[({'pid': 555, 'start': 8}, None), ({'pid': 555, 'start': 8}, 0)]), patch.object(h.time, 'sleep'), \
                 patch.object(h.subprocess, 'Popen', side_effect=spawn) as popen, \
                 patch.object(h.os, 'kill', side_effect=AssertionError('signal')), \
                 patch.object(h.os, 'killpg', side_effect=AssertionError('signal')):
                h.execute(root, 99, 1, items, h.DELEGATED)
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '0')
                state = json.loads((root / 'siena04_handover' / 'state.json').read_text())
                self.assertEqual(set(state['completed']), {'a', 'b', 'c'})
                self.assertEqual(verify.call_count, 3)
                self.assertEqual(state['owned'], {})

    def test_coordinator_failure_reaps_owned_worker_without_signalling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', 'c', *sorted(h.DELEGATED)]]
            tasks[2]['depends_on'] = ['a']
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            from unittest.mock import Mock
            child = Mock(pid=555); child.poll.return_value = None
            def spawn(args, **kwargs):
                attempt = Path(args[3])
                (attempt / 'start.json').write_text(json.dumps({'pid': 555, 'start': 8}))
                return child
            calls = 0
            def check(*args):
                nonlocal calls
                calls += 1
                # Fail at next monitor cycle, after the first launch.
                if calls == 8:
                    raise RuntimeError('coordinator resumed')
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output'), patch.object(h.dag, 'warm_gpu'), \
                 patch.object(h.dag, 'task_command', return_value=['mock']), patch.object(h, 'coordinator', side_effect=check), \
                 patch.object(h, 'validate_observations'), patch.object(h, 'adopted_status', side_effect=[0, None, 0]), \
                 patch.object(h, 'owned_status', side_effect=[({'pid': 555, 'start': 8}, None), ({'pid': 555, 'start': 8}, 0)]), patch.object(h.time, 'sleep'), \
                 patch.object(h.subprocess, 'Popen', side_effect=spawn), \
                 patch.object(h.os, 'kill', side_effect=AssertionError('signal')), \
                 patch.object(h.os, 'killpg', side_effect=AssertionError('signal')):
                with self.assertRaisesRegex(RuntimeError, 'coordinator resumed'):
                    h.execute(root, 99, 1, items, h.DELEGATED)
                child.wait.assert_called_once()
                state = json.loads((root / 'siena04_handover' / 'state.json').read_text())
                self.assertEqual(state['status'], 'failed')
                self.assertEqual(state['owned'], {})

    def test_owned_marker_recovery_and_pid_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            identity = {'pid': 3, 'start': 4}
            (attempt / 'start.json').write_text(json.dumps(identity))
            record = {'identity': identity}
            (attempt / 'go.json').write_text(json.dumps(identity))
            info = {'start': 4, 'state': 'R', 'uid': 7, 'pgrp': 3, 'session': 3}
            with patch.object(h, 'proc', return_value=info), patch.object(h.os, 'getuid', return_value=7):
                self.assertEqual(h.owned_status(attempt, record), (identity, None))
                info['start'] = 5
                with self.assertRaisesRegex(RuntimeError, 'reused'):
                    h.owned_status(attempt, record)
                (attempt / 'exit.json').write_text(json.dumps({**identity, 'exit_code': 0}))
                self.assertEqual(h.owned_status(attempt, record), (identity, 0))
                (attempt / 'exit.json').write_text(json.dumps({'pid': 3, 'start': 5, 'exit_code': 0}))
                with self.assertRaisesRegex(RuntimeError, 'marker'):
                    h.owned_status(attempt, record)

    def test_restart_reconciles_verified_exit_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', 'c', *sorted(h.DELEGATED)]]
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            d = root / 'siena04_handover'; d.mkdir()
            attempt = d / ('attempt-' + 'a' * 32); attempt.mkdir()
            worker = {'pid': 3, 'start': 4}
            (attempt / 'start.json').write_text(json.dumps(worker))
            (attempt / 'go.json').write_text(json.dumps(worker))
            (attempt / 'exit.json').write_text(json.dumps({**worker, 'exit_code': 0}))
            (d / 'drain').touch()
            identity = dict(root=str(root), plan='d', parent=99, parent_start=1, adopted=items,
                            excluded=sorted(h.DELEGATED), original_completed=[], provenance={'assumption': 'test'})
            (d / 'state.json').write_text(json.dumps(dict(identity=identity, completed=['a', 'b'],
                owned={'0': {'id': 'c', 'attempt': attempt.name, 'identity': worker}}, status='running')))
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output') as verify, patch.object(h, 'coordinator'), \
                 patch.object(h, 'validate_observations'), patch.object(h.subprocess, 'Popen', side_effect=AssertionError('launch')):
                h.execute(root, 99, 1, items, h.DELEGATED)
                state = json.loads((d / 'state.json').read_text())
                self.assertEqual(set(state['completed']), {'a', 'b', 'c'})
                self.assertEqual(state['owned'], {})
                self.assertEqual(verify.call_count, 3)

    def test_restart_monitors_live_wrapper_without_duplicate_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', 'c', *sorted(h.DELEGATED)]]
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            d = root / 'siena04_handover'; d.mkdir()
            attempt = d / ('attempt-' + 'b' * 32); attempt.mkdir()
            worker = {'pid': 3, 'start': 4}
            (attempt / 'start.json').write_text(json.dumps(worker))
            (attempt / 'go.json').write_text(json.dumps(worker))
            (d / 'drain').touch()
            identity = dict(root=str(root), plan='d', parent=99, parent_start=1, adopted=items,
                            excluded=sorted(h.DELEGATED), original_completed=[], provenance={'assumption': 'test'})
            (d / 'state.json').write_text(json.dumps(dict(identity=identity, completed=['a', 'b'],
                owned={'0': {'id': 'c', 'attempt': attempt.name, 'identity': worker}}, status='running')))
            info = {'start': 4, 'state': 'R', 'uid': 7, 'pgrp': 3, 'session': 3}
            def finish(_):
                (attempt / 'exit.json').write_text(json.dumps({**worker, 'exit_code': 0}))
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output'), patch.object(h, 'coordinator'), \
                 patch.object(h, 'validate_observations'), patch.object(h, 'proc', return_value=info), \
                 patch.object(h.os, 'getuid', return_value=7), patch.object(h.time, 'sleep', side_effect=finish), \
                 patch.object(h.subprocess, 'Popen', side_effect=AssertionError('duplicate launch')):
                h.execute(root, 99, 1, items, h.DELEGATED)
                state = json.loads((d / 'state.json').read_text())
                self.assertIn('c', state['completed'])
                self.assertEqual(state['owned'], {})

    def test_wrapper_writes_durable_exit_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            identity = {'pid': 12, 'start': 34}
            (attempt / 'go.json').write_text(json.dumps(identity))
            with patch.object(h.os, 'getpid', return_value=12), patch.object(h, 'proc', return_value={'start': 34}), \
                 patch.object(h.subprocess, 'call', return_value=7) as call:
                h.owned_wrapper(attempt, ['mock-command'])
                self.assertEqual(json.loads((attempt / 'start.json').read_text()), identity)
                self.assertEqual(json.loads((attempt / 'exit.json').read_text()), {**identity, 'exit_code': 7})
                call.assert_called_once_with(['mock-command'])

    def test_wrapper_cancel_never_runs_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            (attempt / 'cancel').touch()
            with patch.object(h.os, 'getpid', return_value=12), patch.object(h, 'proc', return_value={'start': 34}), \
                 patch.object(h.subprocess, 'call', side_effect=AssertionError('unexpected command')):
                h.owned_wrapper(attempt, ['mock-command'])
                self.assertEqual(json.loads((attempt / 'exit.json').read_text())['exit_code'], -1)

    def test_exit_marker_race_with_missing_or_zombie_process(self):
        for observation in ('missing', 'zombie'):
            with self.subTest(observation=observation), tempfile.TemporaryDirectory() as tmp:
                attempt = Path(tmp); identity = {'pid': 3, 'start': 4}
                (attempt / 'start.json').write_text(json.dumps(identity))
                (attempt / 'go.json').write_text(json.dumps(identity))
                def finish(pid):
                    (attempt / 'exit.json').write_text(json.dumps({**identity, 'exit_code': 0}))
                    if observation == 'missing':
                        raise FileNotFoundError()
                    return {'start': 4, 'state': 'Z', 'uid': 7, 'pgrp': 3, 'session': 3}
                with patch.object(h, 'proc', side_effect=finish), patch.object(h.os, 'getuid', return_value=7):
                    self.assertEqual(h.owned_status(attempt, {'identity': identity}), (identity, 0))

    def test_drain_cancels_waiting_recovered_wrapper_and_monitors_adopted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', 'c', *sorted(h.DELEGATED)]]
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            d = root / 'siena04_handover'; d.mkdir(); (d / 'drain').touch()
            attempt = d / ('attempt-' + 'c' * 32); attempt.mkdir()
            worker = {'pid': 3, 'start': 4}
            (attempt / 'start.json').write_text(json.dumps(worker))
            identity = dict(root=str(root), plan='d', parent=99, parent_start=1, adopted=items,
                            excluded=sorted(h.DELEGATED), original_completed=[], provenance={'assumption': 'test'})
            (d / 'state.json').write_text(json.dumps(dict(identity=identity, completed=['a'],
                owned={'0': {'id': 'c', 'attempt': attempt.name, 'identity': worker}}, status='running')))
            info = {'start': 4, 'state': 'R', 'uid': 7, 'pgrp': 3, 'session': 3}
            def finish(_):
                self.assertTrue((attempt / 'cancel').exists())
                self.assertFalse((attempt / 'go.json').exists())
                (attempt / 'exit.json').write_text(json.dumps({**worker, 'exit_code': -1, 'error': 'launch cancelled'}))
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output'), patch.object(h, 'coordinator'), patch.object(h, 'validate_observations'), \
                 patch.object(h, 'adopted_status', side_effect=[None, 0]), patch.object(h, 'proc', return_value=info), \
                 patch.object(h.os, 'getuid', return_value=7), patch.object(h.time, 'sleep', side_effect=finish), \
                 patch.object(h.subprocess, 'Popen', side_effect=AssertionError('unexpected launch')):
                h.execute(root, 99, 1, items, h.DELEGATED)
            state = json.loads((d / 'state.json').read_text())
            self.assertEqual(state['status'], 'drained')
            self.assertEqual(state['owned'], {})
            self.assertEqual(set(state['completed']), {'a', 'b'})

    def test_adopted_monitor_failure_still_drains_other_adopted_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tasks = [dict(id=n, output=str(root / n), action='teacher', depends_on=[], priority=0)
                     for n in ['a', 'b', *sorted(h.DELEGATED)]]
            items = [dict(id='a', pid=10, start=1, gpu=0), dict(id='b', pid=11, start=2, gpu=1)]
            (root / 'summary.json').write_text(json.dumps({'root': str(root), 'plan_sha256': 'd', 'completed': []}))
            with patch.object(h.dag, 'build_plan', return_value=tasks), patch.object(h.dag, 'plan_digest', return_value='d'), \
                 patch.object(h.dag, 'verify_task_output') as verify, patch.object(h, 'coordinator'), \
                 patch.object(h, 'validate_observations'), patch.object(h, 'adopted_status', side_effect=[RuntimeError('lost identity'), None, 0]), \
                 patch.object(h.time, 'sleep'), patch.object(h.subprocess, 'Popen', side_effect=AssertionError('unexpected launch')):
                with self.assertRaisesRegex(RuntimeError, 'lost identity'):
                    h.execute(root, 99, 1, items, h.DELEGATED)
                verify.assert_called_once()
            state = json.loads((root / 'siena04_handover/state.json').read_text())
            self.assertEqual(state['completed'], ['b'])
            self.assertIn('0', state['unresolved'])

    def test_missing_owned_marker_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'Ambiguous'):
                h.owned_status(Path(tmp), {})


if __name__ == '__main__':
    unittest.main()
