import json
from pathlib import Path

import torch
from torch import nn
from common import ROOT, config, digest, save_json


def lock_revisions():
    from huggingface_hub import HfApi
    path = ROOT / 'config/revisions.json'
    if path.exists():
        return json.loads(path.read_text())
    revisions = {v['repo']: HfApi().model_info(v['repo']).sha
                 for v in config()['encoders'].values() if 'repo' in v}
    save_json(path, revisions)
    return revisions


def create(name):
    from torchvision import models
    from huggingface_hub import snapshot_download, list_repo_files
    spec = config()['encoders'][name]
    processor = None
    if spec['backend'] == 'torchvision':
        weights = getattr(models, spec['enum'])[spec['weights']]
        model = getattr(models, spec['model'])(weights=weights)
        if name == 'resnet50':
            model.fc = nn.Identity()
        elif name == 'efficientnetv2s':
            model.classifier = nn.Identity()
        else:
            model.head = nn.Identity()
        transform = weights.transforms()
        provenance = {'weights': str(weights), 'url': weights.url}
    else:
        revision = lock_revisions()[spec['repo']]
        files = list_repo_files(spec['repo'], revision=revision)
        weight_pattern = '*.safetensors' if any(p.endswith('.safetensors') for p in files) else '*.bin'
        snapshot = snapshot_download(spec['repo'], revision=revision,
                                     allow_patterns=['*.json', weight_pattern, '*.txt', 'README.md'])
        provenance = {'repo': spec['repo'], 'revision': revision}
        if spec['backend'] == 'transformers':
            from transformers import AutoImageProcessor, AutoModel
            model = AutoModel.from_pretrained(snapshot, local_files_only=True, attn_implementation='eager')
            processor = AutoImageProcessor.from_pretrained(snapshot, local_files_only=True)
            transform = None
        else:
            import timm
            from timm.data import create_transform, resolve_model_data_config
            from timm.layers import SwiGLUPacked
            hf_cfg = json.loads((Path(snapshot) / 'config.json').read_text())
            architecture = hf_cfg['architecture']
            kwargs = dict(hf_cfg.get('model_args', {}))
            kwargs['num_classes'] = 0
            if name == 'uni':
                kwargs.update(init_values=1e-5, dynamic_img_size=True)
            if name == 'virchow2':
                kwargs.update(mlp_layer=SwiGLUPacked, act_layer=nn.SiLU)
            model = timm.create_model(architecture, pretrained=False, **kwargs)
            weights = Path(snapshot) / 'model.safetensors'
            if weights.exists():
                from safetensors.torch import load_file
                state = load_file(str(weights))
            else:
                state = torch.load(Path(snapshot) / 'pytorch_model.bin', map_location='cpu', weights_only=True)
            # Classification checkpoints include the unused head
            state = {k: v for k, v in state.items() if not k.startswith('head.fc.') and not k.startswith('head.weight') and not k.startswith('head.bias')}
            model.load_state_dict(state, strict=True)
            model.pretrained_cfg = hf_cfg['pretrained_cfg']
            transform = create_transform(**resolve_model_data_config(model), is_training=False)
        provenance['files_sha256'] = {p.name: digest(p) for p in Path(snapshot).iterdir() if p.is_file() and p.suffix in ['.json', '.bin', '.safetensors']}
    model.eval().float().requires_grad_(False)
    provenance.update(dimension=spec['dim'], pooling=spec['pooling'], transform=str(processor or transform), dtype='float32', amp=False)
    return model, transform, processor, provenance


def forward(model, x, name):
    if name == 'phikonv2':
        return model(pixel_values=x).last_hidden_state[:, 0]
    output = model(x)
    if name == 'virchow2':
        return torch.cat([output[:, 0], output[:, 5:].mean(1)], dim=-1)
    return output


def preprocess(images, transform, processor):
    if processor is not None:
        return processor(images=images, return_tensors='pt')['pixel_values']
    return torch.stack([transform(image) for image in images])
