import torch
from torch import nn
from rq1_models import Head
from clam_official import CLAM_SB
from transmil_adapted import TransMIL


class Aggregator(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='clam':
            self.net=CLAM_SB(embed_dim=2048,k_sample=3,dropout=0.25,n_classes=2,subtyping=False)
        elif kind=='transmil':self.net=TransMIL(n_classes=2)
        else:self.net=Head(mil=kind=='abmil')

    def forward(self,x,y=None):
        assert x.shape[1:]==(25,2048)
        if self.kind=='transmil':
            logits=self.net(data=x)['logits']
            return logits[:,1]-logits[:,0]
        if self.kind=='clam':
            a,h=self.net.attention_net(x)
            a=a.squeeze(-1)
            pooled=(a.softmax(1).unsqueeze(-1)*h).sum(1)
            logits=self.net.classifiers(pooled)
            if y is not None:
                k=self.net.k_sample
                ids=torch.cat([a.topk(k,dim=1).indices,(-a).topk(k,dim=1).indices],1)
                selected=h.gather(1,ids.unsqueeze(-1).expand(-1,-1,h.shape[-1]))
                inst=torch.stack([c(selected) for c in self.net.instance_classifiers],1)
                inst=inst[torch.arange(len(x),device=x.device),y.long()]
                target=torch.cat([torch.ones(k,device=x.device),torch.zeros(k,device=x.device)]).long()
                self.aux=nn.functional.cross_entropy(inst.flatten(0,1),target.repeat(len(x)))
            return logits[:,1]-logits[:,0]
        if self.kind=='abmil':return self.net(x)
        h=self.net.project(x)
        h=h.mean(1) if self.kind=='mean' else h.max(1).values
        return self.net.classifier(h).squeeze(-1)


def build(kind):return Aggregator(kind)
