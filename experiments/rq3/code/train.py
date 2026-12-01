import argparse
import json
import os
import random
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_auc_score

from common import ROOT, config, digest, rows, save_json, seed_all
from transmil_adapted import TransMIL


def load_features(name):
    folder = ROOT / 'features' / name
    record = json.loads((folder / 'complete.json').read_text())
    assert record['complete'] and not record['benchmark'] and record['roi'] == 14401
    assert record['config_sha256'] == digest(folder / 'config.json')
    arrays, ids, labels = [], [], []
    for filename, sha in sorted(record['shards_sha256'].items()):
        path = folder / filename
        assert digest(path) == sha
        with h5py.File(path) as h:
            assert h['mask'][:].all()
            arrays.append(h['features'][:])
            ids.extend(h['roi_id'].asstr()[:])
            labels.extend(h['label'][:])
    x = np.concatenate(arrays)
    df = rows().set_index('roi_id').loc[ids].reset_index()
    assert len(ids) == len(set(ids)) == 14401
    assert np.array_equal(labels, df.label) and np.isfinite(x).all()
    assert x.shape == (14401,25,config()['encoders'][name]['dim'])
    return x, df


class Bags(Dataset):
    def __init__(self, x, df, split):
        self.x, self.df = x, df
        self.indices = np.flatnonzero(df.split.to_numpy() == split)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = self.indices[i]
        return torch.from_numpy(self.x[index]), torch.tensor(float(self.df.iloc[index].label))


def predict(model, loader, device):
    model.eval()
    output = []
    with torch.inference_mode():
        for x, _ in loader:
            logits = model(data=x.to(device))['logits']
            output.extend((logits[:,1]-logits[:,0]).sigmoid().cpu().numpy())
    return np.asarray(output)


def train(name, seed, smoke=False):
    seed_all(seed)
    cfg = config()
    x, df = load_features(name)
    if smoke:
        ix = df.groupby(['split','label']).head(4).index
        x, df = x[ix], df.loc[ix].reset_index(drop=True)
    out = ROOT / ('smoke' if smoke else 'runs') / f'{name}_s{seed}'
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(encoder=name, seed=seed, experiment=cfg, smoke_test=smoke,
                    feature_config_sha256=digest(ROOT / f'features/{name}/config.json'),
                    nystrom_pinv_scaling='per_bag_native_single_equivalent')
    if (out / 'config.json').exists():
        assert json.loads((out / 'config.json').read_text()) == identity
    save_json(out / 'config.json', identity)
    if (out / 'complete.json').exists():
        return
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = TransMIL(2, input_dim=x.shape[-1]).to(device)
    loaders = {s: DataLoader(Bags(x,df,s), batch_size=cfg['batch_train'], shuffle=s=='train', num_workers=0) for s in ['train','val','test']}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    start, best, bad, history = 0, -1., 0, []
    last = out / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best, bad, history = state['epoch']+1, state['best'], state['bad'], state['history']
        torch.set_rng_state(state['torch_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
    for epoch in range(start, 1 if smoke else cfg['epochs']):
        if bad >= cfg['patience']:
            break
        begin = time.time()
        model.train()
        total, seen = 0., 0
        for step, (features, labels) in enumerate(loaders['train']):
            optimizer.zero_grad(set_to_none=True)
            logits = model(data=features.to(device))['logits']
            loss = nn.functional.binary_cross_entropy_with_logits(logits[:,1]-logits[:,0], labels.to(device))
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += float(loss.detach())*len(labels)
            seen += len(labels)
            if step % 25 == 0:
                save_json(ROOT / f'logs/train_{name}_s{seed}.json', dict(epoch=epoch+1, batch=step+1, batches=len(loaders['train']), smoke=smoke))
        p = predict(model, loaders['val'], device)
        score = float(roc_auc_score(df[df.split=='val'].label, p))
        scheduler.step()
        history.append(dict(epoch=epoch+1, train_loss=total/seen, val_auroc=score, epoch_s=time.time()-begin))
        if score > best + 1e-4:
            best, bad = score, 0
            torch.save(dict(model=model.state_dict(), epoch=epoch+1, val_auroc=best), out/'best.pt.tmp')
            os.replace(out/'best.pt.tmp',out/'best.pt')
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch,
                        best=best,bad=bad,history=history,torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                        python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state() if device=='cuda' else None),out/'last.pt.tmp')
        os.replace(out/'last.pt.tmp',last)
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        print(f'{name} seed={seed} epoch={epoch+1} val_AUROC={score:.4f} patience={bad}/{cfg["patience"]}',flush=True)
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=False)['model'])
    for split in ['val','test']:
        result = df[df.split==split][['roi_id','wsi_id','label','path']].copy()
        result['probability'] = predict(model,loaders[split],device)
        result.to_csv(out/f'{split}.csv',index=False)
    save_json(out/'complete.json',dict(complete=True,epochs=len(history),best_val_auroc=best,training_s=sum(r['epoch_s'] for r in history),smoke_test=smoke))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('encoder', choices=config()['encoders'])
    p.add_argument('--seed',type=int,choices=config()['seeds'],required=True)
    p.add_argument('--smoke',action='store_true')
    a = p.parse_args()
    train(a.encoder,a.seed,a.smoke)
