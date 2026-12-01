"""Prepare isolated run directories and invoke the published experiment code."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
METADATA=REPO/'data/metadata/v2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate():
    expected=json.loads((METADATA/'checksums.json').read_text())
    for name,digest in expected.items():
        assert sha(METADATA/name)==digest, f'Metadata changed: {name}'


def prepare(rq,output):
    validate()
    output.mkdir(parents=True,exist_ok=True)
    for name in ['code','config','artifacts','logs','runs','reports','cache']:
        (output/name).mkdir(exist_ok=True)
    source=REPO/'experiments'/rq
    config=source/'config.json'
    target=output/'config/experiment.json'
    if target.exists():
        assert target.read_bytes()==config.read_bytes(), 'Config changed; use a fresh output directory'
    shutil.copy2(config,target)
    for file in (source/'code').glob('*'):
        if file.is_file():
            dst=output/'code'/file.name
            if dst.exists() and list((output/'runs').glob('*/last.pt')):
                assert sha(file)==sha(dst), 'Code changed after training; use a fresh output directory'
            shutil.copy2(file,dst)
    for file in METADATA.rglob('*'):
        if not file.is_file() or file.name=='checksums.json':continue
        dest=output/'artifacts'/file.relative_to(METADATA)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if file.name=='patches.csv.gz':
            dest.with_suffix('').write_bytes(gzip.decompress(file.read_bytes()))
        else:shutil.copy2(file,dest)
    revisions=source/'revisions.json'
    if revisions.exists():shutil.copy2(revisions,output/'config/revisions.json')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('rq',choices=['rq1','rq2','rq3'])
    p.add_argument('--action',choices=['prepare','check','encode','train','report','full'],default='prepare')
    p.add_argument('--data',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--rq1-output',type=Path)
    p.add_argument('--gpu',default='0')
    a=p.parse_args()
    output=(a.output or REPO/'outputs'/a.rq).resolve()
    assert output != REPO, 'Use an isolated output directory'
    for name in ['data','experiments','notebooks','docs','tests','scripts','requirements','.git']:
        assert not output.is_relative_to(REPO/name), 'Output overlaps versioned source or data'
    if a.data:
        assert not output.is_relative_to(a.data.resolve()), 'Output overlaps source images'
    prepare(a.rq,output)
    env=dict(os.environ,PATHOXAG_ROOT=str(output),CUDA_VISIBLE_DEVICES=a.gpu)
    if a.data:
        assert a.data.is_dir(), 'Data directory not found'
        env['CAMEL_ROOT']=str(a.data.resolve())
    if a.rq1_output:env['PATHOXAG_RQ1_ROOT']=str(a.rq1_output.resolve())
    def call(name,*args):
        subprocess.run([sys.executable,'-u',str(output/'code'/name),*map(str,args)],cwd=output,env=env,check=True)
    if a.action=='prepare':
        print('Prepared:',output);return
    from filelock import FileLock
    with FileLock(str(output/'pipeline.lock'),timeout=0):
        config=json.loads((output/'config/experiment.json').read_text())
        if a.action=='check':
            if a.rq=='rq1':call('validate_runtime.py')
            elif a.rq=='rq2':call('checks.py')
            else:call('checks.py')
            return
        if a.action=='encode' or (a.action=='full' and a.rq!='rq2'):
            assert a.data, '--data is required'
            if a.rq=='rq1':
                call('prepare.py')
                for worker in [0,1]:call('encode.py','--worker',worker)
                call('cache_check.py')
            elif a.rq=='rq2':
                raise ValueError('RQ2 reuses RQ1 features; run --action train/full with --rq1-output')
            else:
                call('verify_data.py')
                call('checks.py')
                for name in config['encoders']:
                    call('tune.py',name)
                    plan=json.loads((output/f'benchmarks/{name}/batch_plan.json').read_text())
                    call('encode.py',name,'--batch',plan['selected']['batch'])
        if a.action in ['train','full']:
            if a.rq=='rq1':
                for exp,branch,size in [('E1','whole',1280),('E1','mil',1280),('E3','whole',640),('E3','whole',320),('E2','whole',1280),('E2','mil',1280)]:
                    for seed in config['seeds']:call('train.py','--experiment',exp,'--branch',branch,'--size',size,'--seed',seed)
            elif a.rq=='rq2':
                assert a.rq1_output, '--rq1-output is required'
                call('prepare_cache.py')
                for kind in ['mean','max','abmil','clam','transmil']:
                    for seed in config['seeds']:call('train.py','--experiment','RQ2','--branch',kind,'--seed',seed)
            else:
                for name in config['encoders']:
                    for seed in config['seeds']:call('train.py',name,'--seed',seed)
        if a.action in ['report','full']:
            call('evaluate.py' if a.rq=='rq1' else 'report.py')


if __name__=='__main__':main()
