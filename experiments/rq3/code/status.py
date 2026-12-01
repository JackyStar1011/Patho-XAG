import json
from pathlib import Path

from common import ROOT
root=ROOT
print('Completed training:',len(list((root/'runs').glob('*/complete.json'))),'/ 35')
print('Completed encoders:',len(list((root/'features').glob('*/complete.json'))),'/ 7')
for path in sorted((root/'logs').glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:4]:
    try:
        print(path.name, json.loads(path.read_text()))
    except (OSError,ValueError):
        pass
