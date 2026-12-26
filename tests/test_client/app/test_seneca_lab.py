"""No GPU, account, coordinator or downloaded code required."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock
import zipfile

from support.stub_client import client
from crowdgpt.client.app import web_app

lab = client.jsapi.lab
lab_runner = lab.lab_runner


class LabTests(unittest.TestCase):
    def setUp(self):
        a = self.api = client.jsapi.Api.__new__(client.jsapi.Api)
        a.thread = None
        a.username = 'anonymous'
        a.stop_event = threading.Event()
        a.stop_after_current_event = threading.Event()
        a.emit = mock.Mock()
        a._lab = self.job = lab.Lab(a)
        a._stop_activity_monitor = mock.Mock()
        self.runner = mock.patch.object(lab_runner,'run',return_value='done')
        self.run_lab = self.runner.start()
        self.addCleanup(self.runner.stop)
        self.addCleanup(self.job.abort)

    def running(self):
        self.api.thread = mock.Mock()
        self.api.thread.is_alive.return_value = True

    def wait(self):
        worker = self.job.worker
        if worker:
            worker.join(3)
            self.assertFalse(worker.is_alive())

    def test_explicit_consent_and_no_public_methods(self):
        self.assertFalse(any(k.startswith('lab_') for k in web_app.WEB_API_METHODS))
        for mode,minutes,consent in [('speed',60,False),('unknown',60,True),('pilot',0,True),
                ('pilot',True,True),('pilot',60,False),('controls',60,True),('all',60,True),
                ('pilot_direct',60,False),('pilot_optimize',60,False),('pilot_unknown',60,True),
                ('reference',60,False),('reference',60,1),('reference',0,True)]:
            self.api.lab_queue(mode,'now',minutes,False,consent)
            self.assertFalse(self.job.busy())
        self.run_lab.assert_not_called()

    def test_repeat_is_async_only_and_graceful_stop_never_restarts_training(self):
        for mode,repeat in [('speed',True),('reference',True),('receipt',True),('pilot',1)]:
            self.api.lab_queue(mode,'now',60,False,True,repeat)
        self.run_lab.assert_not_called()
        self.running()
        self.api.start = mock.Mock()
        signal = threading.Event()
        def fake(mode,minutes,cancel,notify,**kwargs):
            signal.set()
            return 'done' if kwargs['replies'].get(timeout=4)==b's' else 'failed'
        self.run_lab.side_effect = fake
        self.api.lab_queue('pilot_direct','after',60,True,True,True)
        self.job.boundary = True
        self.job.training_ended()
        self.assertTrue(signal.wait(3))
        self.api.lab_finish_block()
        self.api.lab_finish_block()
        self.wait()
        self.assertTrue(self.run_lab.call_args.kwargs['repeat'])
        self.assertTrue(self.job.replies.empty())
        self.assertFalse(self.job.cancel.is_set())
        self.assertEqual(self.job.state['event'],'paused')
        self.api.start.assert_not_called()

    def test_reference_needs_consent_and_can_wait_for_a_safe_boundary(self):
        self.running()
        self.api.lab_queue('reference','now',120,False,True)
        self.assertFalse(self.job.busy())
        self.api.lab_queue('reference','after',120,False,False)
        self.assertFalse(self.api.stop_after_current_event.is_set())
        self.api.lab_queue('reference','after',120,False,True)
        self.assertTrue(self.api.stop_after_current_event.is_set())
        self.run_lab.assert_not_called()
        self.job.boundary = True
        self.job.training_ended()
        self.wait()
        self.run_lab.assert_called_once()
        self.assertEqual(self.run_lab.call_args.args[:2], ('reference',120))

    def test_immediate_never_resumes(self):
        self.api.start = mock.Mock()
        self.api.vram_gb = 6.0
        self.api.lab_queue('speed','now',30,False,True)
        self.wait()
        self.run_lab.assert_called_once()
        self.assertEqual(self.run_lab.call_args.kwargs['vram_gb'],6.0)
        self.api.start.assert_not_called()

    def test_after_drains_upload_and_resumes_only_by_request(self):
        self.running()
        self.api.start = mock.Mock()
        self.api.lab_queue('pilot','after',120,True,True)
        self.assertTrue(self.api.stop_after_current_event.is_set())
        self.assertFalse(self.api.stop_event.is_set())
        self.run_lab.assert_not_called()
        self.job.boundary = True
        with mock.patch.object(lab.upload,'_upload_active',side_effect=[True,True,False]) as active:
            self.job.training_ended()
            self.wait()
        self.assertEqual(active.call_count,3)
        self.api.thread.join.assert_called_once()
        self.api.start.assert_called_once()

    def test_queued_cancel_releases_only_own_request(self):
        self.running()
        self.api.stop_after_current_event.set()
        self.api.lab_queue('pilot','after',60,False,True)
        self.api.lab_cancel()
        self.assertTrue(self.api.stop_after_current_event.is_set())
        self.api.stop_after_current_event.clear()
        self.api.lab_queue('pilot','after',60,False,True)
        self.api.lab_cancel()
        self.assertFalse(self.api.stop_after_current_event.is_set())
        self.run_lab.assert_not_called()

    def test_idle_only_arms_at_confirmed_break(self):
        self.running()
        self.api.lab_queue('speed','idle',60,False,True)
        self.assertFalse(self.api.stop_after_current_event.is_set())
        self.job.cooldown()
        self.assertTrue(self.api.stop_after_current_event.is_set())
        self.api.stop()
        self.job.training_ended()
        self.run_lab.assert_not_called()

    def test_failure_does_not_restart_or_replace_existing_job(self):
        self.running()
        self.api.start = mock.Mock()
        self.run_lab.return_value = 'failed'
        self.api.lab_queue('speed','after',60,True,True)
        self.api.lab_queue('pilot','after',60,True,True)
        self.job.boundary = True
        self.job.training_ended()
        self.wait()
        self.assertEqual(self.run_lab.call_args.args[0],'speed')
        self.api.start.assert_not_called()

    def test_queued_job_does_not_run_on_training_exception(self):
        self.running()
        self.api.lab_queue('pilot','after',60,False,True)
        self.job.training_ended()
        self.assertFalse(self.job.busy())
        self.run_lab.assert_not_called()

    def test_training_start_blocked_during_lab(self):
        self.api._start_training = mock.Mock()
        self.api.lab_queue('speed','idle',60,False,True)
        self.api.start()
        self.api._start_training.assert_not_called()
        self.api.lab_cancel()
        self.wait()
        self.run_lab.assert_not_called()

    def test_setup_permission_is_one_shot_and_bound_to_prompt(self):
        self.running()
        self.api.lab_queue('pilot','after',60,False,True)
        self.api.lab_setup_answer(None,True)
        self.job.publish({"event":"offer"})
        first = self.job.state["choice"]
        self.api.lab_setup_answer("wrong",True)
        self.api.lab_setup_answer(first,1)
        self.assertTrue(self.job.replies.empty())
        self.api.lab_setup_answer(first,False)
        self.api.lab_setup_answer(first,True)
        self.assertIs(self.job.replies.get_nowait(),False)
        self.assertTrue(self.job.replies.empty())
        self.api.lab_cancel()
        self.api.lab_queue('pilot','after',60,False,True)
        self.job.publish({"event":"offer"})
        self.api.lab_setup_answer(first,True)
        self.assertTrue(self.job.replies.empty())

    def test_refresh_never_interrupts_training(self):
        self.running()
        for when in ('now','after','idle'):
            self.api.lab_queue('receipt',when,30,False,True)
            self.assertFalse(self.job.busy())
            self.assertFalse(self.api.stop_after_current_event.is_set())
        self.run_lab.assert_not_called()


class RunnerTests(unittest.TestCase):
    def test_async_startup_reaches_the_pinned_launcher(self):
        for mode in ('pilot','pilot_direct','pilot_optimize'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                script = root/'child.py'
                script.write_text(
                    f"import sys\nassert sys.argv[1:]==['--desktop','{mode}','existing','consent-v1']\n"
                    "print('LAB {\"event\":\"done\"}',flush=True)\n", encoding='ascii')
                with mock.patch.object(Path,'home',return_value=root), \
                        mock.patch.object(lab_runner,'package',return_value=script):
                    self.assertEqual(lab_runner.run(mode,1,threading.Event(),lambda _:None),'done')
                    self.assertEqual(lab_runner.preferred_startup(),mode)

    def test_reference_uses_private_folders_and_preserves_stage_lengths(self):
        # Simulate the pinned kit in the real isolated subprocess. No network or GPU.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            script = root/'start.py'
            script.write_text("""
import sys
from pathlib import Path
FOLDER = Path(__file__).parent
sys.path.insert(0, str(FOLDER))
def check_kit():
    (FOLDER/'checked').touch()
def upload(ticket, archive):
    print('Sending to SENECA 100.0%', end='', flush=True)
    return 'queued'
""", encoding='ascii')
            (root/'desktop.py').write_text("""
import json
def main(app, args):
    assert args == ['reference', 'existing', 'consent-v1']
    folder = app.FOLDER
    folder.mkdir(exist_ok=True)
    assert (folder.parent.parent/'checked').is_file()
    for n in (16, 24, 600):
        print('LAB '+json.dumps(dict(event='stage',case='fla-tuned',total=n)))
        print('LAB '+json.dumps(dict(event='result',case='fla-tuned',speed=4096,loss=4,reserved=10)))
    assert app.upload(None, None)=='queued'
    (folder/'received.txt').touch()
    print('LAB '+json.dumps(dict(event='done')))
""", encoding='ascii')
            (root/'received.txt').write_text('standalone', encoding='ascii')
            pending = root/'desktop-reference'/'1'
            pending.mkdir(parents=True)
            (pending/'progress').touch()
            with mock.patch.object(Path,'home',return_value=root), \
                    mock.patch.object(lab_runner,'package',return_value=script):
                for index in (1, 2):
                    events = []
                    status = lab_runner.run('reference',30,threading.Event(),events.append)
                    self.assertEqual(status, 'done')
                    self.assertEqual([r['total'] for r in events if r['event']=='result'], [16,24,600])
                    self.assertTrue((pending.parent/str(index)/'received.txt').is_file())
            self.assertTrue((pending/'progress').is_file())
            self.assertEqual((root/'received.txt').read_text('ascii'), 'standalone')

    def test_setup_answer_reaches_child_without_closing_cancel_pipe(self):
        import queue
        for choice in (True,False):
            replies = queue.Queue()
            def notify(row):
                if row['event']=='offer':
                    replies.put(choice)
            with tempfile.TemporaryDirectory() as work:
                root = Path(work)
                script = root/'child.py'
                script.write_text(
                    "import sys,os\nassert sys.argv[-2]=='ask'\n"
                    "print('LAB {\"event\":\"offer\",\"space\":22}',flush=True)\n"
                    f"assert os.read(0,1)=={b'y' if choice else b'n'!r}\n"
                    "print('LAB {\"event\":\"done\"}',flush=True)\n", encoding='ascii')
                with mock.patch.object(Path,'home',return_value=root), \
                        mock.patch.object(lab_runner,'package',return_value=script):
                    self.assertEqual(lab_runner.run('speed',1,threading.Event(),notify,replies=replies),'done')

    def test_repeat_consent_and_stop_reach_child_without_eof(self):
        import queue
        replies = queue.Queue()
        def notify(row):
            if row['event']=='session':
                replies.put(b's')
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            script = root/'child.py'
            script.write_text(
                "import sys,os\nassert sys.argv[1:]==['--desktop','pilot_direct','ask','repeat-v1']\n"
                "print('LAB {\"event\":\"session\",\"session\":1}',flush=True)\n"
                "assert os.read(0,1)==b's'\n"
                "print('LAB {\"event\":\"paused\"}',flush=True)\n", encoding='ascii')
            with mock.patch.object(Path,'home',return_value=root), \
                    mock.patch.object(lab_runner,'package',return_value=script):
                result = lab_runner.run('pilot_direct',1,threading.Event(),notify,replies=replies,repeat=True)
                self.assertEqual(result,'paused')
                self.assertEqual(lab_runner.preferred_startup(),'pilot_direct')
                (root/'.cache/crowdgpt-lab/startup.txt').write_text('repeat-v1')
                self.assertEqual(lab_runner.preferred_startup(),'pilot')

    def test_archive_must_match_pin_and_stay_under_root(self):
        with tempfile.TemporaryDirectory() as work:
            for name in ['../bad','SENECA-Lab/../../bad','SENECA-Lab/start.py']:
                b = io.BytesIO()
                with zipfile.ZipFile(b,'w') as z:
                    z.writestr(name,b'test')
                data = b.getvalue()
                with self.assertRaises(ValueError):
                    lab_runner.unpack(Path(work),data)
                with mock.patch.object(lab_runner,'DIGEST',hashlib.sha256(data).hexdigest()):
                    if name.endswith('start.py'):
                        self.assertEqual(lab_runner.unpack(Path(work),data).read_bytes(),b'test')
                    else:
                        with self.assertRaises(ValueError):
                            lab_runner.unpack(Path(work),data)

    def test_full_check_receipt_keeps_only_metrics(self):
        message = lab_runner.message(
            b'LAB {"event":"full_checks","accepted":1,"total":3,"delayed":1,"pending":1,'
            b'"rejected":1,"failed":0,"cosine":-1.0,"ratio":1.4,"ticket":"unused"}')
        self.assertEqual(message, dict(event='full_checks', accepted=1, total=3, delayed=1,
                                       pending=1, rejected=1, failed=0, cosine=-1., ratio=1.4))
        self.assertEqual(lab_runner.message(b'LAB {"event":"full_checks","cosine":null,"ratio":null}'),
                         dict(event='full_checks'))

    def test_environment_and_output(self):
        self.assertEqual(lab_runner.message(b'LAB {"event":"skipped","case":"fla-matched","phase":"unavailable"}'),
                         {'event':'skipped','case':'fla-matched','phase':'unavailable'})
        with mock.patch.dict(os.environ,{'HF_TOKEN':'private','CROWDGPT_TOKEN':'private','AWS_SECRET_ACCESS_KEY':'private'}):
            self.assertNotIn('private',lab_runner.environment().values())
        self.assertEqual(lab_runner.environment(6)['SENECA_DESKTOP_CAP'],'6.0')
        self.assertIsNone(lab_runner.message(b'plain log'))
        self.assertEqual(lab_runner.message(b'LAB {"event":"progress","token":"hidden","speed":800,"loss":NaN}'),
                         {'event':'progress','speed':800})

    def test_cancel_closes_real_child_pipe_and_stops_before_success(self):
        cancel = threading.Event()
        frames = []
        def notify(row):
            frames.append(row['event'])
            cancel.set()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            script = folder/'child.py'
            script.write_text(
                "import sys\n"
                "print('LAB {\"event\":\"setup\"}',flush=True)\n"
                "assert sys.stdin.read() == ''\n"
                "print('LAB {\"event\":\"cancelled\"}',flush=True)\n",
                encoding='ascii')
            with mock.patch.object(Path,'home',return_value=folder), \
                    mock.patch.object(lab_runner,'package',return_value=script):
                status = lab_runner.run('speed',1,cancel,notify)
            self.assertEqual(status,'cancelled')
            self.assertEqual(frames,['setup','cancelled'])

    def test_budget_persists_across_restarts(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/'budget'
            self.assertEqual(lab_runner.Budget(path).change('2026-10',60),60)
            self.assertEqual(lab_runner.Budget(path).change('2026-10',60),0)
            lab_runner.Budget(path).change('2026-10',0,15)
            self.assertEqual(lab_runner.Budget(path).change('2026-10',60),15)
            self.assertEqual(lab_runner.Budget(path).change('2026-11',60),60)

    def test_terminate_ignores_already_exited_process_group(self):
        import subprocess
        import types
        proc = mock.Mock()
        proc.pid = 999999
        proc.poll.return_value = None
        proc.stdin.close.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("cmd", 6), 0]
        fake_os = types.SimpleNamespace(**{
            **vars(os),
            "name": "posix",
            "killpg": mock.Mock(side_effect=ProcessLookupError("already dead")),
        })
        fake_sig = types.SimpleNamespace(SIGKILL=9)
        with mock.patch.object(lab_runner, "os", fake_os), \
             mock.patch.object(lab_runner, "signal", fake_sig):
            lab_runner.terminate(proc)
        fake_os.killpg.assert_called_once_with(999999, 9)

    def test_broken_pipe_on_reply_write_does_not_crash_runner(self):
        import queue
        replies = queue.Queue()
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            script = folder / 'child.py'
            script.write_text(
                "import os, sys, time\n"
                "sys.stdin.close()\n"
                "try:\n"
                "    os.close(0)\n"
                "except OSError:\n"
                "    pass\n"
                "print('LAB {\"event\":\"setup\"}', flush=True)\n"
                "time.sleep(0.6)\n"
                "print('LAB {\"event\":\"done\"}', flush=True)\n",
                encoding='ascii',
            )

            def notify(ev):
                if ev.get('event') == 'setup':
                    replies.put(True)

            with mock.patch.object(Path, 'home', return_value=folder), \
                    mock.patch.object(lab_runner, 'package', return_value=script):
                status = lab_runner.run('speed', 1, threading.Event(), notify, replies=replies)
            self.assertTrue(replies.empty())
            self.assertEqual(status, 'done')
