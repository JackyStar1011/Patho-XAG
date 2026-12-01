import argparse
import json
import os
import time

import h5py
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from common import ROOT, config, data_root, digest, rows, save_json, seed_all
from encoders import create, forward, preprocess


def encode(name, batch=8, benchmark=False):
    seed_all(42)
    assert torch.cuda.is_available(), 'CUDA required'
    assert (ROOT / 'logs/data_verified.json').exists(), 'Run verify-data first'
    df = rows()
    model, transform, processor, provenance = create(name)
    model.to('cuda')
    dim = config()['encoders'][name]['dim']
    out = ROOT / ('benchmarks' if benchmark else 'features') / name
    out.mkdir(parents=True, exist_ok=True)
    state_hash = __import__('hashlib').sha256()
    for key, value in model.state_dict().items():
        state_hash.update(key.encode())
        state_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
    identity = dict(encoder=name, provenance=provenance, weights_state_sha256=state_hash.hexdigest(),
                    manifest_sha256=config()['manifest_sha256'], split_sha256=config()['split_sha256'],
                    shard_rois=32, patches=25, patch_size=256, mask='all_true', dtype='float32')
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == identity, 'Cache configuration changed'
    save_json(out / 'config.json', identity)
    if benchmark:
        # Train ROI from both labels
        selected = df[df.split == 'train'].groupby('label').head(8)
    else:
        selected = df
    started = time.time()
    count = 0
    torch.cuda.reset_peak_memory_stats()
    for start in tqdm(range(0, len(selected), 32), desc=name):
        chunk = selected.iloc[start:start+32]
        path = out / f'part_{start//32:05d}.h5'
        if path.exists():
            with h5py.File(path) as h:
                assert h.attrs['config_sha256'] == digest(out / 'config.json')
                assert list(h['roi_id'].asstr()[:]) == chunk.roi_id.tolist()
                assert h['features'].shape == (len(chunk), 25, dim)
                assert np.isfinite(h['features'][:]).all()
                assert np.array_equal(h['label'][:], chunk.label.to_numpy())
                assert h['mask'][:].all()
            count += len(chunk)
            continue
        images = []
        for row in chunk.itertuples():
            with Image.open(data_root() / row.path) as image:
                image = image.convert('RGB')
                tiles = [image.crop((c*256, r*256, (c+1)*256, (r+1)*256)) for r in range(5) for c in range(5)]
                images.extend(tiles)
        parts = []
        with torch.inference_mode():
            for offset in range(0, len(images), batch):
                x = preprocess(images[offset:offset+batch], transform, processor).to('cuda')
                y = forward(model, x, name).float()
                assert y.ndim == 2 and y.shape[1] == dim and torch.isfinite(y).all()
                parts.append(y.cpu().numpy())
        values = np.concatenate(parts).reshape(len(chunk),25,dim)
        temp = path.with_suffix('.h5.part')
        with h5py.File(temp, 'w') as h:
            h.attrs['config_sha256'] = digest(out / 'config.json')
            h.create_dataset('features', data=np.stack(values).astype('float32'))
            h.create_dataset('roi_id', data=chunk.roi_id.tolist(), dtype=h5py.string_dtype())
            h.create_dataset('mask', data=np.ones((len(chunk), 25), dtype=bool))
            h.create_dataset('coords', data=np.array([[r,c,c*256,r*256] for r in range(5) for c in range(5)], dtype='int32'))
            h.create_dataset('label', data=chunk.label.to_numpy())
        os.replace(temp, path)
        count += len(chunk)
        save_json(ROOT / f'logs/encode_{name}.json', dict(benchmark=benchmark, roi=count, total=len(selected), elapsed_s=time.time()-started))
    torch.cuda.synchronize()
    record = dict(complete=True, benchmark=benchmark, roi=count, elapsed_s=time.time()-started,
                  batch=batch, peak_vram_mib=torch.cuda.max_memory_allocated()/1024**2,
                  config_sha256=digest(out / 'config.json'),
                  shards_sha256={p.name: digest(p) for p in sorted(out.glob('part_*.h5'))})
    save_json(out / 'complete.json', record)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('encoder', choices=config()['encoders'])
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--benchmark', action='store_true')
    a = p.parse_args()
    assert a.batch > 0
    encode(a.encoder, a.batch, a.benchmark)
