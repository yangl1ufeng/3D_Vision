"""Tilted observations must remain measured samples, never executable proxies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from object_segmentation import SegmentationSession, digest
from prepare_segmented_candidates import export


class MeasuredCandidatesTests(unittest.TestCase):
    def test_tilt_preserved_and_output_cannot_be_an_executable_scene(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root/'capture'
            capture.mkdir()
            depth = np.ones((160, 240), dtype=np.float32)
            depth[50:90, 80:120] = .88 + np.arange(40)[:, None]*.001
            np.save(capture/'depth_m.npy', depth)
            Image.new('RGB', (240, 160), (80, 100, 160)).save(capture/'rgb.png')
            intrinsic = dict(width=240, height=160, fx=400., fy=400., cx=120., cy=80.)
            (capture/'report.json').write_text(json.dumps({'aligned_depth_intrinsic': intrinsic}))
            session = SegmentationSession(capture)
            item = session.add('倾斜的自定义物品')
            session.click(item, 'positive', 90, 60)
            mask = np.zeros(depth.shape, dtype=bool)
            mask[50:90, 80:120] = True
            session.accept(item, mask, {'source': 'synthetic slope'})
            saved = session.export(root/'segmented')
            before = {p: digest(p) for parent in (capture, saved) for p in parent.rglob('*') if p.is_file()}
            config = {'objects_upright_on_table': False,
                      'table_rois': [[0,0,70,40], [160,0,240,40], [0,110,100,160]]}
            with patch('prepare_segmented_candidates.make_preview'):
                out, manifest = export(saved, config, root/'output')
            name = item.name
            folder = out/'objects'/name
            raw = np.load(folder/'raw_table_points.npy')
            indices = np.load(folder/'retained_raw_indices.npy')
            measured = np.load(folder/'filtered_table_points.npy')
            uv = np.load(folder/'raw_pixels_uv.npy')
            z = depth[uv[:, 1], uv[:, 0]]
            camera = np.column_stack(((uv[:, 0]-120)*z/400, (uv[:, 1]-80)*z/400, z))
            expected = (camera-np.array(manifest['table_origin_camera_m'])) @ np.array(manifest['R_table_to_camera'])
            np.testing.assert_allclose(raw, expected, atol=1e-7)
            np.testing.assert_array_equal(measured, raw[indices])
            # A flattened/uprighted synthetic surface would lose this 39 mm slope.
            self.assertGreater(np.ptp(measured[:, 2]), .035)
            model = np.load(out/'targets'/name/'input/target_robot_points.npy')
            np.testing.assert_array_equal(model, measured+[.55, 0, 0])
            self.assertFalse(manifest['object_pose_modified'])
            self.assertFalse(manifest['execution_eligible'])
            self.assertFalse(manifest['collision_proxies_created'])
            self.assertFalse((out/'scene.json').exists())
            self.assertEqual(before, {p: digest(p) for p in before})
            with self.assertRaises(FileExistsError), patch('prepare_segmented_candidates.make_preview'):
                export(saved, config, out)


if __name__ == '__main__':
    unittest.main()
