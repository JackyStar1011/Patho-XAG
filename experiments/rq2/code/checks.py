import time
import json
import numpy as np
import torch
from common import ROOT,set_seed,save_json
from aggregators import build

def checks():
    set_seed(42);device='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.randn(4,25,2048,device=device);y=torch.tensor([0.,1.,0.,1.],device=device)
    result={}
    for kind in ['mean','max','abmil','clam','transmil']:
        model=build(kind).to(device).eval()
        with torch.no_grad():
            actual=model(x,y)
            assert actual.shape==(4,) and torch.isfinite(actual).all()
            if kind=='clam':
                refs=[model.net(x[i],label=y[i].long().view(1),instance_eval=True) for i in range(4)]
                expected=torch.cat([r[0][:,1]-r[0][:,0] for r in refs])
                torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-4)
                torch.testing.assert_close(model.aux,torch.stack([r[-1]['instance_loss'] for r in refs]).mean(),atol=1e-5,rtol=1e-4)
            if kind in ['mean','max','abmil','clam']:
                torch.testing.assert_close(actual,model(x[:,torch.randperm(25,device=device)],y),atol=1e-5,rtol=1e-4)
        model.train();start=time.time();out=model(x,y)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(out,y)
        if kind=='clam':loss=.7*loss+.3*model.aux
        loss.backward();assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if device=='cuda':torch.cuda.synchronize()
        result[kind]=dict(forward_backward='passed',seconds=time.time()-start)
        del model
    # PPEG must retain the 5x5 positions, not behave like an unordered pool.
    model=build('transmil').to(device).eval()
    with torch.no_grad():assert not torch.allclose(model(x),model(x.flip(1)),atol=1e-6)
    save_json(ROOT/'checks.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':checks()
