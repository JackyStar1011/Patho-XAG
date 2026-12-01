import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import ROOT, config, rows, save_json, seed_all
from transmil_adapted import TransMIL


def checks():
    seed_all(42)
    results = {}
    df = rows()
    assert len(df)==14401 and df.roi_id.is_unique and df.pixel_sha256.is_unique
    assert df.groupby('wsi_id').split.nunique().max()==1
    for dim in sorted({v['dim'] for v in config()['encoders'].values()}):
        model=TransMIL(2,input_dim=dim).eval()
        x=torch.randn(3,25,dim)
        with torch.no_grad():
            a=model(data=x)['logits'].softmax(-1)
            b=torch.cat([model(data=y[None])['logits'].softmax(-1) for y in x])
        difference=float((a-b).abs().max())
        assert difference<2e-5, difference
        model.train()
        model(data=x)['logits'].square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        results[str(dim)]={'batch_single_max_difference':difference,'backward_finite':True}
    # Synthetic training and resume; no CAMEL training
    import train
    with tempfile.TemporaryDirectory() as temp:
        fixture=Path(temp)
        (fixture/'features/fixture').mkdir(parents=True)
        (fixture/'features/fixture/config.json').write_text('{}')
        cfg=dict(config(),epochs=2,batch_train=4)
        fake=pd.DataFrame([dict(roi_id=f'{s}_{i}',wsi_id=f'{s}_{i}',label=i%2,path=f'{s}_{i}.png',split=s)
                           for s in ['train','val','test'] for i in range(8)])
        x=np.random.default_rng(42).normal(size=(24,25,32)).astype('float32')
        oldroot,oldconfig,oldload=train.ROOT,train.config,train.load_features
        try:
            train.ROOT=fixture
            train.config=lambda:cfg
            train.load_features=lambda _: (x,fake)
            train.train('fixture',42)
            folder=fixture/'runs/fixture_s42'
            before=(folder/'test.csv').read_bytes()
            (folder/'complete.json').unlink()
            train.train('fixture',42)
            assert (folder/'test.csv').read_bytes()==before
            assert len(pd.read_csv(folder/'history.csv'))==2
        finally:
            train.ROOT,train.config,train.load_features=oldroot,oldconfig,oldload
    save_json(ROOT/'logs/checks.json',dict(complete=True,dimensions=results,synthetic_train_resume=True,
                                          real_weights_tested=False,gpu_benchmark_done=False))
    print('PASS: metadata, dimensions, batch independence, gradients, synthetic training/resume')


if __name__=='__main__':
    checks()
