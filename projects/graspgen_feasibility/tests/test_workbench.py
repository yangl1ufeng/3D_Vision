"""Workstation input isolation, honest statuses, and task dispatch regressions."""
import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
from PIL import Image

from workbench import server


def encoded_array(array):
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    return base64.b64encode(out.getvalue()).decode()


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / 'runs/gemini_static').mkdir(parents=True)
        self.patcher = patch.object(server, 'PROJECT', self.root)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.temp.cleanup)

    def capture(self):
        rgb = io.BytesIO()
        Image.new('RGB', (6, 4), 'red').save(rgb, format='PNG')
        report = {'depth_unit': 'm', 'aligned_depth_intrinsic': {'fx': 1, 'fy': 1, 'cx': 3, 'cy': 2}}
        return {'name': 'new_scene', 'files': {
            'rgb.png': base64.b64encode(rgb.getvalue()).decode(),
            'depth_m.npy': encoded_array(np.ones((4, 6), np.float32)),
            'report.json': base64.b64encode(json.dumps(report).encode()).decode()}}

    def test_path_escape_and_secrets_blocked(self):
        for value in ('../outside.json', '.git/config', '.env', 'runs/../../secret'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                server.inside(value)

    def test_import_preserves_bytes_and_rejects_overwrite(self):
        payload = self.capture()
        result = server.import_capture(payload)
        for name, data in payload['files'].items():
            self.assertEqual((self.root / result['id'] / name).read_bytes(), base64.b64decode(data))
        with self.assertRaises(FileExistsError):
            server.import_capture(payload)

    def test_import_rejects_bad_dimensions_without_creating_folder(self):
        payload = self.capture()
        payload['files']['depth_m.npy'] = encoded_array(np.ones((2, 2)))
        with self.assertRaises(ValueError):
            server.import_capture(payload)
        self.assertFalse((self.root / 'runs/gemini_static/new_scene').exists())

    def test_import_rejects_nonfinite_depth(self):
        payload = self.capture()
        payload['files']['depth_m.npy'] = encoded_array(np.full((4, 6), np.nan))
        with self.assertRaises(ValueError):
            server.import_capture(payload)

    def test_import_rejects_extra_files_and_unsafe_name(self):
        for change in ('extra', 'name'):
            payload = self.capture()
            if change == 'extra':
                payload['files']['executable.py'] = ''
            else:
                payload['name'] = '../other'
            with self.subTest(change=change), self.assertRaises(ValueError):
                server.import_capture(payload)

    def test_import_rejects_wrong_units(self):
        payload = self.capture()
        report = json.loads(base64.b64decode(payload['files']['report.json']))
        report['depth_unit'] = 'mm'
        payload['files']['report.json'] = base64.b64encode(json.dumps(report).encode()).decode()
        with self.assertRaises(ValueError):
            server.import_capture(payload)

    def test_restart_never_reports_old_job_as_live(self):
        folder = self.root / '.cache/jobs'
        (folder / 'old').mkdir(parents=True)
        (folder / 'old/job.json').write_text(json.dumps({'id': 'old', 'status': 'running'}))
        jobs = server.Jobs(folder)
        self.assertEqual(jobs.list()[0]['status'], 'interrupted')

    def test_old_running_experiment_is_unconfirmed(self):
        directory = self.root / 'runs/automatic_clearing/test'
        directory.mkdir(parents=True)
        (directory / 'summary.json').write_text('{"status":"running","steps":[]}')
        with patch.object(server, 'JOBS') as jobs:
            jobs.list.return_value = []
            self.assertEqual(server.run_record(directory / 'summary.json')['status'], 'unconfirmed')

    def test_task_dispatch_rejects_arbitrary_command(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        with patch.object(server.subprocess, 'Popen') as launch:
            with self.assertRaises(ValueError):
                jobs.start({'action': 'shell', 'command': 'echo unsafe'})
            launch.assert_not_called()

    def test_replay_cannot_use_other_scene(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        with patch.object(server.subprocess, 'Popen') as launch:
            with self.assertRaises(ValueError):
                jobs.start({'action': 'replay', 'scene': 'runs/other/scene.json'})
            launch.assert_not_called()

    def test_concurrent_jobs_rejected(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        jobs.records['live'] = {'id': 'live', 'status': 'running'}
        with self.assertRaisesRegex(ValueError, '已有任务'):
            jobs.start({'action': 'reconstruct'})

    def test_dispatch_uses_known_python_and_argument_list(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        python = self.root / '.venv-vision/Scripts/python.exe'
        python.parent.mkdir(parents=True)
        python.touch()
        with patch.object(server.subprocess, 'Popen') as launch, patch.object(server.threading, 'Thread'):
            launch.return_value = Mock(pid=123)
            result = jobs.start({'action': 'reconstruct'})
            self.assertEqual(launch.call_args.args[0], [str(python), '-u', 'reconstruction_window.py'])
            self.assertNotIn('shell', launch.call_args.kwargs)
            self.assertEqual(result['status'], 'running')

    def test_experimental_switches_are_explicit_and_written_to_config(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        python = self.root / '.venv-sim/Scripts/python.exe'
        python.parent.mkdir(parents=True)
        python.touch()
        scene = {'id': 'runs/test/scene.json', 'objects': [{'name': 'goal'}],
                 'observation_ranking_supported': True}
        with patch.object(server, 'catalog', return_value={'scenes': [scene]}), \
             patch.object(server.subprocess, 'Popen') as launch, patch.object(server.threading, 'Thread'):
            launch.return_value = Mock(pid=123)
            jobs.start({'action': 'automatic', 'scene': scene['id'], 'target': 'goal',
                        'count': 200, 'observation_ranking': True, 'lookahead': True})
            args = launch.call_args.args[0]
            config = server.read(args[args.index('--config')+1])
            self.assertTrue(config['observation_ranking']['enabled'])
            self.assertTrue(config['lookahead']['enabled'])
            self.assertEqual(config['lookahead']['candidate_limit'], 200)

    def test_experimental_switch_rejects_unsupported_scene_and_string_boolean(self):
        jobs = server.Jobs(self.root / '.cache/jobs')
        scene = {'id': 'runs/test/scene.json', 'objects': [{'name': 'goal'}]}
        request = {'action': 'automatic', 'scene': scene['id'], 'target': 'goal'}
        with patch.object(server, 'catalog', return_value={'scenes': [scene]}), \
             patch.object(server.subprocess, 'Popen') as launch:
            for update in ({'observation_ranking': True}, {'lookahead': 'false'}):
                with self.assertRaises(ValueError):
                    jobs.start({**request, **update})
            launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
