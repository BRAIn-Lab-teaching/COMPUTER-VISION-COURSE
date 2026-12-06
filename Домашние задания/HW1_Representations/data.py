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


def few_shot(records, n, seed=17):
    labels = sorted({r['label'] for r in records})
    out = []
    for y in labels:
        rows = sorted((r for r in records if r['label'] == y), key=lambda r: digest([seed, r['id']]))
        if len(rows) < n:
            raise ValueError(f'Для класса {y} доступно {len(rows)} < {n}')
        out.extend(rows[:n])
    return out


def prepare_pets(root):
    from torchvision.datasets import OxfordIIITPet
    OxfordIIITPet(root, split='trainval', download=True)
    OxfordIIITPet(root, split='test', download=True)
    base = root / 'oxford-iiit-pet'
    rows, names = ([], {})
    for split in ['trainval', 'test']:
        parsed = []
        for line in (base / 'annotations' / f'{split}.txt').read_text().splitlines():
            if not line or line.startswith('#'):
                continue
            name, label, *_ = line.split()
            y = int(label) - 1
            names[y] = name.rsplit('_', 1)[0]
            parsed.append({'id': name, 'label': y, 'image': str((base / 'images' / f'{name}.jpg').relative_to(root)), 'mask': str((base / 'annotations' / 'trimaps' / f'{name}.png').relative_to(root))})
        if split == 'test':
            for y in sorted(names):
                selected = sorted((r for r in parsed if r['label'] == y), key=lambda r: digest(r['id']))[:10]
                rows.extend((dict(r, split='test') for r in selected))
        else:
            for y in sorted(names):
                selected = sorted((r for r in parsed if r['label'] == y), key=lambda r: digest([17, r['id']]))
                rows.extend((dict(r, split='val' if i < 10 else 'train') for i, r in enumerate(selected)))
    return (rows, [names[i] for i in sorted(names)], {'dataset': 'Oxford-IIIT Pet', 'split_seed': 17})


def prepare_data(root):
    """Скачать данные и вернуть records, classes и сведения об источнике."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'manifest.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    records, classes, source = prepare_pets(root)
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
