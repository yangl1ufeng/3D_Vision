"""Editable, named SAM2 selections for a raw RGB-D capture (no scene required)."""
from dataclasses import dataclass, field
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_name(value):
    name = unicodedata.normalize('NFC', value.strip())
    if (not name or len(name) > 64 or name.endswith('.') or
            any(ord(c) < 32 or c in '<>:"/\\|?*' for c in name) or
            re.fullmatch(r'(CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³])(?:\..*)?', name, re.I)):
        raise ValueError('名称须为 1–64 个字符，不能使用文件路径符号或 Windows 保留名称。')
    return name


@dataclass
class Selection:
    name: str
    clicks: list = field(default_factory=list)
    mask: object = None
    report: dict = field(default_factory=dict)

    def points(self, kind):
        return [[x, y] for label, x, y in self.clicks if label == kind]

    def invalidate(self):
        self.mask = None
        self.report = {}


class SegmentationSession:
    def __init__(self, capture):
        path = Path(capture).resolve()
        self.capture = path.parent if path.is_file() else path
        self.assets = {name: self.capture / name for name in ('rgb.png', 'depth_m.npy', 'report.json')}
        for path in self.assets.values():
            if not path.is_file():
                raise ValueError(f'采集目录缺少 {path.name}，请选择含完整 RGB-D 数据的目录。')
        with Image.open(self.assets['rgb.png']) as source:
            self.rgb = np.array(source.convert('RGB'))
        self.depth = np.load(self.assets['depth_m.npy'], allow_pickle=False)
        if self.depth.shape != self.rgb.shape[:2] or not np.issubdtype(self.depth.dtype, np.number):
            raise ValueError('彩色图与深度图的尺寸或数据类型不匹配。')
        json.loads(self.assets['report.json'].read_text(encoding='utf-8-sig'))
        self.hashes = {name: digest(path) for name, path in self.assets.items()}
        self.objects = []
        self.dirty = False
        self.last_output = None
        self._overlap_undo = None

    def check_name(self, name, current=None):
        name = checked_name(name)
        if any(item is not current and item.name.casefold() == name.casefold() for item in self.objects):
            raise ValueError('已有同名物品，请使用不同名称。')
        return name

    def add(self, name):
        item = Selection(self.check_name(name))
        self.objects.append(item)
        self.dirty = True
        return item

    def rename(self, item, name):
        item.name = self.check_name(name, item)
        self.dirty = True

    def click(self, item, kind, x, y):
        h, w = self.depth.shape
        if kind not in ('positive', 'negative') or not (0 <= x < w and 0 <= y < h):
            raise ValueError('提示点必须位于图片范围内。')
        item.clicks.append((kind, float(x), float(y)))
        item.invalidate()
        self.dirty = True

    def validate_mask(self, item, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.depth.shape or not mask.any():
            raise ValueError('分割结果为空或尺寸不正确，请调整提示点。')
        if not item.points('positive'):
            raise ValueError('请至少添加一个物品点。')
        for kind, x, y in item.clicks:
            if bool(mask[int(y), int(x)]) != (kind == 'positive'):
                raise ValueError('分割未满足提示点，请调整后重新生成。')
        valid = mask & np.isfinite(self.depth) & (self.depth > .2) & (self.depth < 2.)
        if valid.sum() < 100:
            raise ValueError('选区内有效深度点少于 100，请检查物品区域和采集深度。')
        return mask

    def accept(self, item, mask, report):
        mask = self.validate_mask(item, mask)
        item.mask = mask.copy()
        item.report = dict(report)
        self.dirty = True

    def conflicts(self):
        conflicts = []
        for index, first in enumerate(self.objects):
            if first.mask is None:
                continue
            for second in self.objects[index + 1:]:
                if second.mask is not None:
                    count = int((first.mask & second.mask).sum())
                    if count:
                        conflicts.append((first.name, second.name, count))
        return conflicts

    def _selection_signature(self):
        return [(id(item), item.name, tuple(item.clicks),
                 None if item.mask is None else hashlib.sha256(item.mask.tobytes()).hexdigest(),
                 json.dumps(item.report, sort_keys=True, ensure_ascii=False)) for item in self.objects]

    def resolve_overlaps(self):
        """Assign each shared pixel to its nearest positive prompt among claimants.

        Positive prompt pixels are protected explicitly. Non-overlap regions and
        the total union are unchanged. This is a 2D heuristic, not an inference
        of occluded surfaces or ground-truth object order. Validate all proposals
        before committing any of them so a small/invalid object cannot disappear.
        """
        if not self.objects or any(item.mask is None for item in self.objects):
            raise ValueError('请先为列表中的全部物品生成区域，再一键消除重叠。')
        count = np.zeros(self.depth.shape, dtype=np.uint32)
        for item in self.objects:
            self.validate_mask(item, item.mask)
            count += item.mask
        y, x = np.nonzero(count > 1)
        if not len(x):
            return {'overlap_pixels': 0, 'removed_pixels': {item.name: 0 for item in self.objects}}
        # Sort names for deterministic tie-breaking independent of list order.
        items = sorted(self.objects, key=lambda item: item.name.casefold())
        claims = {}
        for index, item in enumerate(items):
            for px, py in item.points('positive'):
                pixel = (int(py), int(px))
                if pixel in claims and claims[pixel] != index:
                    other = items[claims[pixel]]
                    raise ValueError(f'“{other.name}”与“{item.name}”的物品点落在同一像素，请移动其中一个提示点。')
                claims[pixel] = index
        best_distance = np.full(len(x), np.inf)
        owners = np.full(len(x), -1, dtype=np.int32)
        for index, item in enumerate(items):
            distances = np.full(len(x), np.inf)
            for px, py in item.points('positive'):
                distances = np.minimum(distances, (x.astype(float)-px)**2 + (y.astype(float)-py)**2)
            wins = item.mask[y, x] & (distances < best_distance)
            owners[wins], best_distance[wins] = index, distances[wins]
        # Protect even fractional clicks that fall in the same integer pixel.
        overlap_indices = np.full(self.depth.shape, -1, dtype=np.int32)
        overlap_indices[y, x] = np.arange(len(x))
        for pixel, index in claims.items():
            position = overlap_indices[pixel]
            if position >= 0:
                owners[position] = index
        proposals, removed = [], {}
        for index, item in enumerate(items):
            mask = item.mask.copy()
            mask[y, x] = owners == index
            try:
                self.validate_mask(item, mask)
            except ValueError as exc:
                raise ValueError(f'“{item.name}”自动处理后区域不足或不符合提示：{exc} 所有物品均保持原样。') from exc
            removed[item.name] = int(item.mask.sum()-mask.sum())
            report = copy.deepcopy(item.report)
            report.setdefault('automatic_overlap_history', []).append({
                'method': 'nearest_positive_prompt_v1',
                'scope': '2D visible-mask overlap only; no hidden-surface completion',
                'tie_break': 'casefolded object name',
                'competing_objects': [other.name for other in items],
                'overlap_pixels_in_scene': int(len(x)), 'removed_pixels': removed[item.name],
                'mask_pixels_before': int(item.mask.sum()), 'mask_pixels_after': int(mask.sum())})
            proposals.append((item, mask, report))
        before = [(item, item.mask.copy(), copy.deepcopy(item.report)) for item in self.objects]
        for item, mask, report in proposals:
            item.mask, item.report = mask, report
        self._overlap_undo = (before, self._selection_signature())
        self.dirty = True
        return {'overlap_pixels': int(len(x)), 'removed_pixels': removed}

    def undo_overlap_resolution(self):
        if self._overlap_undo is None:
            raise ValueError('没有可撤销的自动去重操作。')
        before, after = self._overlap_undo
        if self._selection_signature() != after:
            raise ValueError('自动去重后已编辑物品，无法直接撤销；请重新生成需要调整的区域。')
        for item, mask, report in before:
            item.mask, item.report = mask, report
        self._overlap_undo = None
        self.dirty = True

    def export(self, output):
        if not self.objects:
            raise ValueError('请先添加并分割至少一件物品。')
        missing = [item.name for item in self.objects if item.mask is None]
        if missing:
            raise ValueError('这些物品还需要生成区域：' + '、'.join(missing))
        # Do not silently change a user's masks by assigning overlap to list order.
        conflicts = self.conflicts()
        if conflicts:
            a, b, count = conflicts[0]
            raise ValueError(f'“{a}”与“{b}”重叠 {count} 像素。请点击“一键消除全部重叠”后保存。')
        if any(digest(path) != self.hashes[name] for name, path in self.assets.items()):
            raise ValueError('原始采集文件已变化，请重新打开照片后分割。')
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        config = {'capture': str(self.capture), 'objects': {}}
        report = {'capture': str(self.capture), 'source_sha256': self.hashes,
                  'created_at': datetime.now().astimezone().isoformat(),
                  'source': 'interactive user named objects; no fixed object count',
                  'objects': {}}
        session = {'version': 1, 'capture': str(self.capture), 'source_sha256': self.hashes, 'objects': []}
        overlay = self.rgb.astype(np.float32).copy()
        palette = [(35, 210, 110), (60, 160, 255), (255, 180, 40), (210, 90, 230), (30, 220, 220), (255, 90, 100)]
        from click_selection import preview
        for index, item in enumerate(self.objects):
            mask_path = output / f'{item.name}_mask.png'
            Image.fromarray(item.mask.astype(np.uint8) * 255).save(mask_path)
            preview(self.rgb, item.mask).save(output / f'{item.name}_preview.png')
            config['objects'][item.name] = {'positive': item.points('positive'), 'negative': item.points('negative')}
            valid = item.mask & np.isfinite(self.depth) & (self.depth > .2) & (self.depth < 2.)
            report['objects'][item.name] = {**item.report, 'mask_pixels': int(item.mask.sum()),
                'valid_depth_pixels': int(valid.sum()), 'valid_depth_fraction': float(valid.sum()/item.mask.sum()),
                'mask_sha256': digest(mask_path), 'overlay_color_rgb': palette[index % len(palette)]}
            session['objects'].append({'name': item.name, 'clicks': item.clicks,
                                      'mask': mask_path.name, 'report': report['objects'][item.name]})
            overlay[item.mask] = .55 * overlay[item.mask] + .45 * np.asarray(palette[index % len(palette)])
        Image.fromarray(overlay.astype(np.uint8)).save(output / 'all_objects_preview.png')
        for name, data in [('config.json', config), ('segmentation.json', report), ('session.json', session)]:
            (output / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        self.dirty = False
        self.last_output = output
        return output

    @classmethod
    def restore(cls, folder):
        folder = Path(folder).resolve()
        data = json.loads((folder / 'session.json').read_text(encoding='utf-8'))
        if data.get('version') != 1:
            raise ValueError('不支持的分割记录版本。')
        session = cls(data['capture'])
        if session.hashes != data['source_sha256']:
            raise ValueError('原始采集文件与保存时不同，不能复用这些掩码。')
        for saved in data['objects']:
            item = session.add(saved['name'])
            for kind, x, y in saved['clicks']:
                session.click(item, kind, x, y)
            mask_path = (folder / saved['mask']).resolve()
            if mask_path.parent != folder or digest(mask_path) != saved['report']['mask_sha256']:
                raise ValueError('掩码路径或校验值不正确。')
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert('L')) > 0
            session.accept(item, mask, saved['report'])
        session.dirty = False
        session.last_output = folder
        return session


def image_point(x, y, canvas_size, image_size):
    """Return native image coordinates, excluding the fit-to-window margins."""
    cw, ch = canvas_size
    iw, ih = image_size
    scale = min(cw / iw, ch / ih)
    width, height = max(1, round(iw * scale)), max(1, round(ih * scale))
    left, top = (cw - width) / 2, (ch - height) / 2
    if not (left <= x < left + width and top <= y < top + height):
        return None
    return (x - left) * iw / width, (y - top) * ih / height
