import argparse
import gc
import time

from PIL import Image
import torch
from common import ROOT, config, data_root, rows, save_json, seed_all
from encoders import create, forward, preprocess


def tune(name):
    seed_all(42)
    model, transform, processor, provenance = create(name)
    model.to('cuda')
    row = rows().query('split == "train"').iloc[0]
    with Image.open(data_root()/row.path) as image:
        patch=image.convert('RGB').crop((0,0,256,256))
    base=preprocess([patch],transform,processor)
    def probe(batch):
        x=base.repeat(batch,1,1,1).to('cuda')
        with torch.inference_mode():
            y=forward(model,x,name)
            assert y.shape==(batch,config()['encoders'][name]['dim']) and torch.isfinite(y).all()
        torch.cuda.synchronize()
    probe(1)
    measurements=[]
    for batch in [8,16,32,64,128,256]:
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        start=time.time()
        try:
            probe(batch);probe(batch)
            elapsed=time.time()-start
            peak=torch.cuda.max_memory_allocated()/1024**2
            measurements.append(dict(batch=batch,patches_per_second=2*batch/elapsed,peak_vram_mib=peak))
            print(name,measurements[-1],flush=True)
            if peak>20000:
                break
        except torch.cuda.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache()
            break
    candidates=[v for v in measurements if v['peak_vram_mib']<21000]
    assert candidates
    best=max(candidates,key=lambda v:v['patches_per_second'])
    save_json(ROOT/f'benchmarks/{name}/batch_plan.json',dict(selected=best,measurements=measurements,fp32=True,amp=False,provenance=provenance))
    print('SELECTED',name,best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('encoder',choices=config()['encoders'])
    tune(p.parse_args().encoder)
