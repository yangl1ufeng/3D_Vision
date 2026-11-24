"""Protect measured sample identity and reject invalid scene assumptions."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from object_segmentation import SegmentationSession, digest
from reconstruct_segmented_scene import build, clean_points, POLICY
from simulation.scene_spec import load_scene


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.capture = self.root/'capture'
        self.capture.mkdir()
        depth = np.ones((160, 240), dtype=np.float32)
        depth[50:90, 50:90] = .9
        depth[50:90, 140:180] = .88
        Image.new('RGB', (240, 160), (40, 100, 160)).save(self.capture/'rgb.png')
        np.save(self.capture/'depth_m.npy', depth)
        intrinsic = dict(width=240, height=160, fx=400., fy=400., cx=120., cy=80.)
        (self.capture/'report.json').write_text(json.dumps({'aligned_depth_intrinsic': intrinsic}))
        session = SegmentationSession(self.capture)
        for name, x in [('自定义盒子', 50), ('another_object', 140)]:
            item = session.add(name)
            session.click(item, 'positive', x+10, 60)
            mask = np.zeros(depth.shape, dtype=bool)
            mask[50:90, x:x+40] = True
            session.accept(item, mask, {'source': 'synthetic test'})
        self.saved = session.export(self.root/'segmented')
        self.config = {'objects_upright_on_table': True,
                       'table_rois': [[0,0,70,40], [160,0,240,40], [0,110,100,160]],
                       'objects': {'自定义盒子': {'shape':'box'}, 'another_object': {'shape':'solid_cylinder_proxy'}},
                       'target': 'another_object'}

    def tearDown(self):
        self.temp.cleanup()

    def test_export_is_measured_subset_and_preserves_arbitrary_targets(self):
        before = {p: digest(p) for parent in (self.capture, self.saved) for p in parent.iterdir() if p.is_file()}
        with patch('reconstruct_segmented_scene.make_preview'):
            out = build(self.saved, self.config, self.root/'output')
        spec = load_scene(out/'scene.json')
        self.assertEqual(spec.target, 'another_object')
        self.assertEqual(set(spec.geometry['objects']), set(self.config['objects']))
        fit = json.loads((out/'scene_fit.json').read_text(encoding='utf-8'))
        self.assertLess(fit['table_fit_p95_error_m'], 1e-6)
        for name in self.config['objects']:
            folder = out/'objects'/name
            raw = np.load(folder/'raw_table_points.npy')
            retained = np.load(folder/'retained_raw_indices.npy')
            filtered = np.load(folder/'filtered_table_points.npy')
            np.testing.assert_array_equal(filtered, raw[retained])
            self.assertGreater(len(filtered), 100)
            self.assertFalse(spec.geometry['objects'][name]['grasp_points_proxy_crop'])
            self.assertEqual(load_scene(out/'scene.json', name).target, name)
        self.assertEqual(before, {p: digest(p) for p in before})
        with self.assertRaises(FileExistsError):
            build(self.saved, self.config, out)

    def test_incorrect_assumptions_or_table_selection_rejected(self):
        cases = [({'objects_upright_on_table': False}, '直立'),
                 ({'table_rois': [[45,45,95,95], [160,0,240,40], [0,110,100,160]]}, '覆盖'),
                 ({'objects': {'missing': {'shape':'box'}}}, '完全一致'),
                 ({'table_rois': [[0,0,70,40]]}, '三块')]
        for update, message in cases:
            config = deepcopy(self.config)
            config.update(update)
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, message):
                build(self.saved, config, self.root/'rejected')
            self.assertFalse((self.root/'rejected').exists())

    def test_separate_depth_cluster_is_traceable_and_filter_can_be_disabled(self):
        x, y = np.meshgrid(np.arange(15)*.003, np.arange(15)*.003)
        main = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .1)))
        detached = main[:12]+[.3, 0, 0]
        original = np.vstack((main, detached, [[0,0,-.01]]))
        _, voxel, kept, sizes = clean_points(original, POLICY)
        self.assertEqual(len(voxel), len(main)+len(detached))
        self.assertEqual(len(kept), len(main))
        self.assertEqual(sizes, [len(main), len(detached)])
        self.assertTrue(np.all(kept < len(main)))
        _, _, unfiltered, _ = clean_points(original, dict(POLICY, keep_largest_component=False))
        self.assertEqual(set(unfiltered), set(voxel))


if __name__ == '__main__':
    unittest.main()
