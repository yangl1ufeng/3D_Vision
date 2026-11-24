"""Protect named exports, raw capture identity and editable multi-object masks."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from object_segmentation import SegmentationSession, checked_name, image_point


class ObjectSegmentationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.capture = self.root/'L1'
        self.capture.mkdir()
        Image.new('RGB', (240, 160), (90, 110, 140)).save(self.capture/'rgb.png')
        np.save(self.capture/'depth_m.npy', np.ones((160, 240), dtype=np.float32))
        (self.capture/'report.json').write_text('{}')
        self.session = SegmentationSession(self.capture)

    def tearDown(self):
        self.temp.cleanup()

    def add_mask(self, name, x=10, y=10):
        item = self.session.add(name)
        self.session.click(item, 'positive', x+5, y+5)
        mask = np.zeros(self.session.depth.shape, dtype=bool)
        mask[y:y+15, x:x+15] = True
        self.session.accept(item, mask, {'model': 'test fixture'})
        return item

    def test_arbitrary_count_unicode_names_and_roundtrip(self):
        for index in range(8):
            self.add_mask(f'物品{index}', x=10+index*25)
        output = self.session.export(self.root/'saved')
        restored = SegmentationSession.restore(output)
        self.assertEqual([item.name for item in restored.objects], [f'物品{i}' for i in range(8)])
        self.assertFalse(restored.dirty)
        config = json.loads((output/'config.json').read_text(encoding='utf-8'))
        report = json.loads((output/'segmentation.json').read_text(encoding='utf-8'))
        self.assertEqual(len(config['objects']), 8)
        self.assertEqual(len(report['objects']), 8)
        for old, new in zip(self.session.objects, restored.objects):
            np.testing.assert_array_equal(old.mask, new.mask)
            self.assertEqual(old.points('positive'), new.points('positive'))
            self.assertTrue((output/f'{new.name}_preview.png').is_file())
        with self.assertRaises(FileExistsError):
            self.session.export(output)

    def test_new_click_invalidates_saved_mask(self):
        item = self.add_mask('杯子')
        self.session.click(item, 'negative', 100, 100)
        self.assertIsNone(item.mask)
        with self.assertRaisesRegex(ValueError, '需要生成区域'):
            self.session.export(self.root/'bad')
        self.assertFalse((self.root/'bad').exists())

    def test_rename_and_windows_name_collisions(self):
        item = self.add_mask('Cup')
        with self.assertRaises(ValueError):
            self.session.add('cup')
        for name in ('../bad', 'CON', 'LPT1.txt', 'NUL', '', 'bad.', 'a:b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                checked_name(name)
        self.session.rename(item, '马克杯')
        out = self.session.export(self.root/'renamed')
        self.assertTrue((out/'马克杯_mask.png').is_file())
        self.assertFalse((out/'Cup_mask.png').exists())

    def test_overlap_is_not_silently_assigned(self):
        first = self.add_mask('first')
        self.add_mask('second', x=20)
        original = first.mask.copy()
        with self.assertRaisesRegex(ValueError, '重叠'):
            self.session.export(self.root/'overlap')
        np.testing.assert_array_equal(original, first.mask)
        self.assertFalse((self.root/'overlap').exists())

    def test_source_and_mask_tampering_are_rejected(self):
        self.add_mask('test')
        out = self.session.export(self.root/'saved')
        Image.new('L', (240, 160), 255).save(out/'test_mask.png')
        with self.assertRaisesRegex(ValueError, '校验'):
            SegmentationSession.restore(out)
        (self.capture/'report.json').write_text('{"changed":true}')
        with self.assertRaisesRegex(ValueError, '原始采集'):
            self.session.export(self.root/'changed')
        with self.assertRaisesRegex(ValueError, '原始采集'):
            SegmentationSession.restore(out)

    def test_auto_overlap_preserves_union_prompts_and_nonshared_pixels(self):
        self.add_mask('left', x=10)
        self.add_mask('middle', x=20)
        self.add_mask('right', x=30)
        before = [item.mask.copy() for item in self.session.objects]
        count = np.stack(before).sum(axis=0)
        result = self.session.resolve_overlaps()
        self.assertEqual(result['overlap_pixels'], int((count > 1).sum()))
        after = np.stack([item.mask for item in self.session.objects])
        self.assertTrue(np.all(after.sum(axis=0) <= 1))
        np.testing.assert_array_equal(after.any(axis=0), count > 0)
        for item, original in zip(self.session.objects, before):
            np.testing.assert_array_equal(item.mask[count == 1], original[count == 1])
            self.assertTrue(item.mask[15, int(item.points('positive')[0][0])])
        output = self.session.export(self.root/'resolved')
        restored = SegmentationSession.restore(output)
        self.assertEqual(restored.conflicts(), [])
        self.assertEqual(restored.objects[0].report['automatic_overlap_history'][0]['method'],
                         'nearest_positive_prompt_v1')
        self.assertEqual(self.session.resolve_overlaps()['overlap_pixels'], 0)
        self.session.undo_overlap_resolution()
        for item, original in zip(self.session.objects, before):
            np.testing.assert_array_equal(item.mask, original)
            self.assertNotIn('automatic_overlap_history', item.report)

    def test_auto_overlap_is_independent_of_list_order(self):
        self.add_mask('left', x=10)
        self.add_mask('right', x=20)
        self.session.resolve_overlaps()
        expected = {item.name: item.mask.copy() for item in self.session.objects}
        self.session.undo_overlap_resolution()
        self.session.objects.reverse()
        self.session.resolve_overlaps()
        for item in self.session.objects:
            np.testing.assert_array_equal(item.mask, expected[item.name])

    def test_auto_overlap_preserves_fractional_positive_clicks(self):
        for name, point in [('first', (10.99, 10.99)), ('second', (10.01, 11.01))]:
            item = self.session.add(name)
            self.session.click(item, 'positive', *point)
            mask = np.zeros(self.session.depth.shape, bool)
            mask[:50, :50] = True
            self.session.accept(item, mask, {})
        self.session.resolve_overlaps()
        self.assertTrue(self.session.objects[0].mask[10, 10])
        self.assertTrue(self.session.objects[1].mask[11, 10])

    def test_auto_overlap_failure_does_not_partly_modify_masks(self):
        for name, point in [('first', (1, 5)), ('second', (2, 5))]:
            item = self.session.add(name)
            self.session.click(item, 'positive', *point)
            mask = np.zeros(self.session.depth.shape, bool)
            mask[:10, :20] = True
            self.session.accept(item, mask, {})
        before = [item.mask.copy() for item in self.session.objects]
        with self.assertRaisesRegex(ValueError, '所有物品均保持原样'):
            self.session.resolve_overlaps()
        for item, original in zip(self.session.objects, before):
            np.testing.assert_array_equal(item.mask, original)
            self.assertEqual(item.report, {})

    def test_auto_overlap_reports_conflicting_seeds_and_stale_undo(self):
        self.add_mask('first')
        second = self.add_mask('second')
        with self.assertRaisesRegex(ValueError, '同一像素'):
            self.session.resolve_overlaps()
        second.clicks = [('positive', 19., 19.)]
        self.session.resolve_overlaps()
        self.session.rename(second, 'renamed')
        with self.assertRaisesRegex(ValueError, '已编辑物品'):
            self.session.undo_overlap_resolution()

    def test_invalid_depth_or_wrong_shape_cannot_be_saved(self):
        item = self.session.add('target')
        self.session.click(item, 'positive', 5, 5)
        with self.assertRaisesRegex(ValueError, '尺寸'):
            self.session.accept(item, np.ones((20, 20), bool), {})
        self.session.depth[:] = 0
        with self.assertRaisesRegex(ValueError, '有效深度'):
            self.session.accept(item, np.ones((160, 240), bool), {})

    def test_prompt_disagreement_is_rejected(self):
        item = self.add_mask('target')
        self.session.click(item, 'negative', 12, 12)
        mask = np.zeros((160, 240), bool)
        mask[10:25, 10:25] = True
        with self.assertRaisesRegex(ValueError, '提示点'):
            self.session.accept(item, mask, {})

    def test_scaled_image_coordinates_exclude_margins(self):
        # A 1280x720 image in a square canvas has top/bottom margins.
        self.assertEqual(image_point(400, 400, (800, 800), (1280, 720)), (640, 360))
        self.assertIsNone(image_point(400, 100, (800, 800), (1280, 720)))
        self.assertIsNone(image_point(800, 400, (800, 800), (1280, 720)))
        self.assertEqual(image_point(0, 175, (800, 800), (1280, 720)), (0, 0))


if __name__ == '__main__':
    unittest.main()
