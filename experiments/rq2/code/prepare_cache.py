from common import FEATURE_ROOT
import h5py
import numpy as np
from common import ROOT,rows,digest,save_json,coordinates

def prepare():
    out=ROOT/'cache'
    key=digest(FEATURE_ROOT/'config.json')
    if (out/'patches.npy').exists():
        import json
        assert json.loads((out/'features.json').read_text())['source_config_sha256']==key
        return
    array=np.lib.format.open_memmap(out/'patches.tmp.npy',mode='w+',dtype='float32',shape=(14401,25,2048))
    ids=[];offset=0
    for p in sorted((FEATURE_ROOT).glob('part_*.h5')):
        with h5py.File(p,'r') as h:
            a=h['patches'][:];assert np.isfinite(a).all()
            assert h['mask'][:].all()
            assert np.array_equal(h['coords'][:],np.tile(coordinates(),(len(a),1,1)))
            array[offset:offset+len(a)]=a;offset+=len(a)
            ids.extend(h['roi_id'].asstr()[:])
    assert offset==14401 and len(set(ids))==14401
    array.flush();del array
    df=rows().set_index('roi_id').loc[ids].reset_index()
    df.to_csv(out/'feature_meta.csv',index=False)
    save_json(out/'features.json',dict(source_config_sha256=key,rows=14401,shape=[14401,25,2048],dtype='float32'))
    (out/'patches.tmp.npy').replace(out/'patches.npy')
    print('CONTIGUOUS CACHE READY',flush=True)

if __name__=='__main__':prepare()
