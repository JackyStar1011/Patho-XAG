import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet50, ResNet50_Weights


class Head(nn.Module):
    def __init__(self, mil=False, dim=2048):
        super().__init__()
        self.mil = mil
        self.project = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Dropout(0.25))
        if mil:
            self.attention_v = nn.Sequential(nn.Linear(512, 128), nn.Tanh())
            self.attention_u = nn.Sequential(nn.Linear(512, 128), nn.Sigmoid())
            self.attention_w = nn.Linear(128, 1)
        self.classifier = nn.Linear(512, 1)

    def forward(self, x, mask=None):
        x = self.project(x)
        if self.mil:
            if mask is not None and not mask.any(dim=1).all():
                raise ValueError("Empty bag")
            a = self.attention_w(self.attention_v(x) * self.attention_u(x)).squeeze(-1)
            if mask is not None:
                a = a.masked_fill(~mask, float("-inf"))
            x = torch.sum(x * a.softmax(dim=1).unsqueeze(-1), dim=1)
        return self.classifier(x).squeeze(-1)


class Finetune(nn.Module):
    def __init__(self, mil=False, pretrained=True):
        super().__init__()
        encoder = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(*list(encoder.children())[:7])
        self.layer4 = encoder.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.stem.requires_grad_(False)
        self.head = Head(mil)
        self.mil = mil

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        for module in self.layer4.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def forward(self, x):
        b = x.shape[0]
        if self.mil:
            x = x.flatten(0, 1)
        with torch.no_grad():
            x = self.stem(x)
        if self.training:
            x = checkpoint(self.layer4, x, use_reentrant=False)
        else:
            x = self.layer4(x)
        x = self.pool(x).flatten(1)
        if self.mil:
            x = x.reshape(b, 25, 2048)
        return self.head(x)
