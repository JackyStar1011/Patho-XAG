"""Read-only audit of files visible to Git before sharing."""
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]


def audit():
    raw=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard','-z'],cwd=ROOT)
    names=sorted(set(x.decode('utf-8') for x in raw.split(b'\0') if x))
    files=[ROOT/n for n in names if (ROOT/n).is_file()]
    patterns=[re.compile(r'hf_[A-Za-z0-9]{25,}'),re.compile(r'-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----'),re.compile(r'(?i)["\x27]refresh_token["\x27]\s*:\s*["\x27][^"\x27]+')]
    findings=[]
    for p in files:
        relative=p.relative_to(ROOT).as_posix()
        if p.stat().st_size>=50*1024**2:findings.append({'file':relative,'reason':'file >= 50 MiB'})
        if relative.startswith(('codex_workspace/','data/raw/','outputs/')):
            findings.append({'file':relative,'reason':'private or generated path visible to Git'})
        texts=[]
        if p.suffix=='.docx':
            with ZipFile(p) as z:texts=[z.read(n).decode('utf-8',errors='ignore') for n in z.namelist() if n.endswith('.xml')]
        elif p.suffix in ['.py','.md','.json','.txt','.ipynb','.csv','.sh','.ps1']:
            texts=[p.read_text(encoding='utf-8-sig',errors='ignore')]
        if any(pattern.search(text) for text in texts for pattern in patterns):
            findings.append({'file':relative,'reason':'possible credential; inspect locally, never print the value'})
    result=dict(files=len(files),bytes=sum(p.stat().st_size for p in files),findings=findings,staged_files=subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).decode().splitlines())
    print(json.dumps(result,indent=2))
    if findings:raise SystemExit(1)


if __name__=='__main__':audit()
