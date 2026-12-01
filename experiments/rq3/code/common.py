import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get('PATHOXAG_ROOT', Path(__file__).resolve().parents[3] / "outputs/rq3")).resolve()
SETTINGS = {'bootstrap_samples': 2000}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')
    os.replace(tmp, path)


def config():
    return json.loads((ROOT / 'config/experiment.json').read_text())


def rows():
    parts = []
    for split in ['train', 'val', 'test']:
        df = pd.read_csv(ROOT / f'artifacts/splits/{split}.csv', dtype={'wsi_id': str})
        df['split'] = split
        parts.append(df)
    return pd.concat(parts).sort_values('filename').reset_index(drop=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def data_root():
    return Path(os.environ.get('CAMEL_ROOT', ROOT / 'data/CAMEL_dedup')).resolve()


def validate_images():
    from PIL import Image
    from tqdm import tqdm
    df = rows()
    manifest = pd.read_csv(ROOT / 'artifacts/manifest.csv', dtype={'wsi_id': str})
    assert len(df) == len(manifest) == 14401
    assert df.roi_id.is_unique and df.pixel_sha256.is_unique
    assert set(df.roi_id) == set(manifest.roi_id)
    assert df.groupby('wsi_id').split.nunique().max() == 1
    assert df.groupby('pixel_sha256').split.nunique().max() == 1
    assert digest(ROOT / 'artifacts/splits/frozen.json') == config()['split_sha256']
    assert digest(ROOT / 'artifacts/manifest.csv') == config()['manifest_sha256']
    for row in tqdm(df.itertuples(), total=len(df), desc='Verify images'):
        path = data_root() / row.path
        assert path.resolve().is_relative_to(data_root())
        assert digest(path) == row.file_sha256, f'Hash mismatch: {row.path}'
        with Image.open(path) as image:
            image.load()
            assert image.size == (1280, 1280) and image.mode == 'RGB'
    save_json(ROOT / 'logs/data_verified.json', {'complete': True, 'roi_count': len(df), 'data_root': str(data_root()), 'manifest_sha256': config()['manifest_sha256']})
