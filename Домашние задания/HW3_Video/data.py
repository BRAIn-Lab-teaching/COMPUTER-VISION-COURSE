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


def grouped_split(records, seed=17):
    by_class = {}
    for r in records:
        by_class.setdefault(r['label'], set()).add(r['group'])
    mapping = {}
    for label, groups in sorted(by_class.items()):
        groups = sorted(groups, key=lambda g: digest([seed, g]))
        if len(groups) < 3:
            raise ValueError(f'Для класса {label} меньше трёх независимых групп')
        n = max(1, round(len(groups) * 0.2))
        for i, g in enumerate(groups):
            mapping[g] = 'test' if i < n else 'val' if i < 2 * n else 'train'
    return [dict(r, split=mapping[r['group']]) for r in records]


def prepare_ucf(root):
    from huggingface_hub import HfApi, hf_hub_download
    repo = 'sayakpaul/ucf101-subset'
    revision = HfApi().dataset_info(repo).sha
    archive = hf_hub_download(repo, 'UCF101_subset.tar.gz', repo_type='dataset', revision=revision)
    destination = root / 'ucf'
    destination.mkdir(exist_ok=True)
    if not (destination / 'extracted.ok').exists():
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                target = safe_path(destination, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(member) as src, target.open('wb') as dst:
                        import shutil
                        shutil.copyfileobj(src, dst)
        (destination / 'extracted.ok').touch()
    paths = sorted((p for p in destination.rglob('*') if p.suffix.lower() in {'.avi', '.mp4'}))
    classes = sorted({p.parent.name for p in paths})
    if not paths:
        raise ValueError('В архиве не обнаружены видеозаписи')
    rows, seen = ([], set())
    for p in paths:
        if p.stem in seen:
            continue
        seen.add(p.stem)
        match = re.search('_g(\\d+)_c\\d+', p.stem)
        if not match:
            raise ValueError('Нельзя восстановить группу UCF101: ' + p.name)
        rows.append({'id': p.stem, 'label': classes.index(p.parent.name), 'group': p.parent.name + '_g' + match.group(1), 'video': str(p.relative_to(root))})
    rows = grouped_split(rows, 17)
    capped = []
    for s, n in [('train', 30), ('val', 10), ('test', 10)]:
        for y in range(len(classes)):
            chosen = sorted((r for r in rows if r['split'] == s and r['label'] == y), key=lambda r: digest(r['id']))[:n]
            if not chosen:
                raise ValueError(f'Нет класса {y} в {s}; проверьте состав архива')
            capped.extend(chosen)
    return (capped, classes, {'dataset': repo, 'revision': revision, 'split_seed': 17, 'split': 'regrouped by UCF group'})


def prepare_data(root):
    """Скачать данные и вернуть records, classes и сведения об источнике."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'manifest.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    records, classes, source = prepare_ucf(root)
    result = {'records': records, 'classes': classes, 'source': source}
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)
    return result


def video_info(root, record):
    """Число кадров, частота, ширина и высота исходного видео."""
    import cv2
    capture = cv2.VideoCapture(str(safe_path(root, record['video'])))
    try:
        if not capture.isOpened():
            raise OSError('Не удалось открыть видео: ' + record['video'])
        return {
            'frames': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': float(capture.get(cv2.CAP_PROP_FPS)),
            'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def read_frames(root, record, indices):
    """RGB-кадры по заданным индексам в переданном порядке."""
    import cv2
    capture = cv2.VideoCapture(str(safe_path(root, record['video'])))
    try:
        if not capture.isOpened():
            raise OSError('Не удалось открыть видео: ' + record['video'])
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        result = []
        for index in indices:
            if int(index) != index or not 0 <= index < total:
                raise IndexError(f'Индекс кадра {index}; длина видео {total}')
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                raise OSError(f'Не прочитан кадр {index}: ' + record['video'])
            result.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return result
    finally:
        capture.release()
