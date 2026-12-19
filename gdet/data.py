"""Read BOP-Industrial test frames and map them to network coordinates."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)
MEAN = torch.tensor([.485, .456, .406])[:, None, None]
STD = torch.tensor([.229, .224, .225])[:, None, None]


def _find(folder, index):
    for suffix in ('.png', '.tif', '.tiff', '.jpg'):
        path = folder / f'{index:06d}{suffix}'
        if path.is_file():
            return path
    raise FileNotFoundError(folder / f'{index:06d}.*')


def _frames(root, split, sensor):
    targets = root / 'test_targets_bop19.json'
    if split == 'test' and targets.is_file():
        return sorted({(int(t['scene_id']), int(t['im_id'])) for t in json.loads(targets.read_text())})
    return sorted((int(scene.name), int(index)) for scene in (root / split).iterdir() if scene.name.isdigit()
                  for index in json.loads((scene / f'scene_camera_{sensor}.json').read_text()))


def _to_metres(raw, depth_scale):
    valid = np.isfinite(raw) & (raw > 0)
    return np.where(valid, raw, 0.).astype(np.float32) * np.float32(depth_scale / 1000.), valid


class BOPFrames(Dataset):
    """One RGB-D stream of a BOP dataset in its official folder layout.

    ``resize`` stretches the full frame to the input size. ``crop`` keeps the aspect
    ratio of a centred window and letterboxes it. Intrinsics follow either mapping.
    """

    def __init__(self, root, config, split='test', limit=None):
        self.root, self.split, self.config = Path(root), split, config
        self.sensor, self.kind = config['sensor'], config['appearance']
        self.hw = config['input']['height'], config['input']['width']
        self.crop = config['input'].get('center_crop')
        self.frames = _frames(self.root, split, self.sensor)[:limit]
        self.cameras = {}

    def __len__(self):
        return len(self.frames)

    def camera(self, scene, index):
        if scene not in self.cameras:
            path = self.root / self.split / f'{scene:06d}' / f'scene_camera_{self.sensor}.json'
            self.cameras[scene] = json.loads(path.read_text())
        return self.cameras[scene][str(index)]

    def depth_path(self, scene, index):
        return _find(self.root / self.split / f'{scene:06d}' / f'depth_{self.sensor}', index)

    def __getitem__(self, i):
        scene, index = self.frames[i]
        image = _find(self.root / self.split / f'{scene:06d}' / f'{self.kind}_{self.sensor}', index)
        camera = self.camera(scene, index)
        load = self._load_crop if self.crop else self._load_resize
        x, depth, valid, K, mapping = load(image, self.depth_path(scene, index), camera)
        inputs = dict(appearance=(x - MEAN) / STD, depth=torch.from_numpy(depth)[None],
                      valid=torch.from_numpy(valid)[None], K=K)
        return inputs, mapping

    def _load_resize(self, image_path, depth_path, camera):
        h, w = self.hw
        with Image.open(image_path) as image:
            source_w, source_h = image.size
            rgb = np.array(image.convert('RGB').resize((w, h), Image.Resampling.BILINEAR))
        with Image.open(depth_path) as image:
            raw = np.array(image.resize((w, h), Image.Resampling.NEAREST))
        depth, valid = _to_metres(raw, float(camera['depth_scale']))
        sx, sy = w / source_w, h / source_h
        K = torch.tensor(camera['cam_K'], dtype=torch.float32).reshape(3, 3)
        K = K.new_tensor([[sx, 0., (sx - 1.) * .5], [0., sy, (sy - 1.) * .5], [0., 0., 1.]]) @ K
        mapping = dict(size=(source_w, source_h), scale=1., shift=(0., 0.), origin=(0, 0))
        return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255., depth, valid, K, mapping

    def _load_crop(self, image_path, depth_path, camera):
        h, w = self.hw
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        source_h, source_w = gray.shape
        crop_w, crop_h = round(source_w * self.crop), round(source_h * self.crop)
        left, top = (source_w - crop_w) // 2, (source_h - crop_h) // 2
        scale = min(w / crop_w, h / crop_h)
        shift = (w - crop_w * scale) / 2, (h - crop_h * scale) / 2
        # Box edges use ``shift``. Pixel centres carry the extra half-pixel term.
        affine = np.array([[scale, 0., shift[0] + scale * .5 - .5], [0., scale, shift[1] + scale * .5 - .5]])
        window = slice(top, top + crop_h), slice(left, left + crop_w)
        gray = cv2.warpAffine(gray[window], affine, (w, h), flags=cv2.INTER_LINEAR)
        depth = cv2.warpAffine(raw[window], affine, (w, h), flags=cv2.INTER_NEAREST).astype(np.float32)
        depth *= np.float32(camera['depth_scale'] / 1000)
        K = np.vstack([affine, [0., 0., 1.]]) @ np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
        K = torch.tensor(K @ np.array(camera['cam_K']).reshape(3, 3), dtype=torch.float32)
        mapping = dict(size=(w, h), scale=scale, shift=shift, origin=(left, top))
        return torch.from_numpy(gray).float().div(255.)[None].expand(3, -1, -1), depth, depth > 0, K, mapping


def collate(batch):
    inputs, mappings = zip(*batch)
    return {key: torch.stack([x[key] for x in inputs]) for key in inputs[0]}, list(mappings)
