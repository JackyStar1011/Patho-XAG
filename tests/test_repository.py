import ast
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
META=ROOT/'data/metadata/v2'


class RepositoryTests(unittest.TestCase):
    def test_metadata_hashes_and_split(self):
        for name,digest in json.loads((META/'checksums.json').read_text()).items():
            self.assertEqual(hashlib.sha256((META/name).read_bytes()).hexdigest(),digest)
        records=[];groups=[]
        for name,count in [('train',10051),('val',2165),('test',2185)]:
            with (META/f'splits/{name}.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),count)
            records+=rows
            groups.append(({r['wsi_id'] for r in rows},{r['pixel_sha256'] for r in rows}))
        self.assertEqual(len({r['roi_id'] for r in records}),14401)
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i][0]&groups[j][0]);self.assertFalse(groups[i][1]&groups[j][1])

    def test_preparation_without_images(self):
        with tempfile.TemporaryDirectory() as d:
            for rq in ['rq1','rq2','rq3']:
                output=Path(d)/rq
                subprocess.run([sys.executable,str(ROOT/'scripts/run_experiment.py'),rq,'--output',str(output)],check=True,capture_output=True)
                self.assertEqual((output/'artifacts/manifest.csv').read_bytes(),(META/'manifest.csv').read_bytes())
                self.assertEqual((output/'artifacts/patches.csv').read_bytes(),gzip.decompress((META/'patches.csv.gz').read_bytes()))
                self.assertTrue((output/'config/experiment.json').exists())
                subprocess.run([sys.executable,str(ROOT/'scripts/run_experiment.py'),rq,'--output',str(output)],check=True,capture_output=True)

    def test_code_syntax_and_notebook_outputs(self):
        for base in ['experiments','scripts','tests']:
            for p in (ROOT/base).rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
        for path in (ROOT/'notebooks').glob('*.ipynb'):
            nb=json.loads(path.read_text(encoding='utf-8'))
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    self.assertEqual(cell['outputs'],[]);self.assertIsNone(cell['execution_count'])

    def test_transmil_batch_independence(self):
        import torch
        code=ROOT/'experiments/rq3/code'
        sys.path.insert(0,str(code))
        try:
            from transmil_adapted import TransMIL
            torch.set_num_threads(2);torch.manual_seed(42)
            model=TransMIL(2,input_dim=768).eval()
            x=torch.randn(3,25,768)
            with torch.no_grad():
                batch=model(data=x)['Y_prob']
                single=torch.cat([model(data=row[None])['Y_prob'] for row in x])
            torch.testing.assert_close(batch,single,rtol=1e-5,atol=1e-6)
        finally:sys.path.remove(str(code))


if __name__=='__main__':unittest.main()
