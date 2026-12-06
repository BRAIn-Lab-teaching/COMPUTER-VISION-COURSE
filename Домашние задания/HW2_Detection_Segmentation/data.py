"""Загрузка данных и фиксированные разбиения."""
import hashlib
import json
import re
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Путь выходит из каталога данных')
    return path


def select_split(records, split, limit=None):
    rows = sorted((r for r in records if r['split'] == split), key=lambda r: digest(r['id']))
    return rows if limit is None else rows[:limit]


def prepare_penn(root):
    from torchvision.datasets.utils import download_and_extract_archive
    url = 'https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip'
    if not (root / 'PennFudanPed' / 'PNGImages').exists():
        download_and_extract_archive(url, str(root), filename='PennFudanPed.zip')
    paths = sorted((root / 'PennFudanPed' / 'PNGImages').glob('*.png'), key=lambda p: digest([17, p.stem]))
    if len(paths) != 170:
        raise ValueError(f'Ожидалось 170 изображений, получено {len(paths)}')
    rows = []
    for i, p in enumerate(paths):
        maskpath = root / 'PennFudanPed' / 'PedMasks' / f'{p.stem}_mask.png'
        mask = np.asarray(Image.open(maskpath))
        boxes, instances = ([], [])
        for k in np.unique(mask):
            if k == 0:
                continue
            yy, xx = np.where(mask == k)
            boxes.append([int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1])
            instances.append(int(k))
        rows.append({'id': p.stem, 'split': 'train' if i < 100 else 'val' if i < 130 else 'test', 'image': str(p.relative_to(root)), 'mask': str(maskpath.relative_to(root)), 'boxes': boxes, 'instances': instances})
    return (rows, ['person'], {'dataset': url, 'split_seed': 17})


def prepare_data(root):
    """Скачать данные и вернуть records, classes и сведения об источнике."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'manifest.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    records, classes, source = prepare_penn(root)
    result = {'records': records, 'classes': classes, 'source': source}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)
    return result


def load_image(root, record):
    """Исходное изображение в RGB без изменения размера."""
    with Image.open(safe_path(root, record['image'])) as image:
        return image.convert('RGB')


def load_mask(root, record):
    """Исходная маска с целочисленными идентификаторами пикселей."""
    with Image.open(safe_path(root, record['mask'])) as image:
        return np.asarray(image).copy()
