import h5py
import numpy as np
import pandas as pd
from common import ROOT, digest, rows, save_json

def check_cache():
    index = []
    cfg_hash = digest(ROOT / "artifacts/encode/config.json")
    for path in sorted((ROOT / "artifacts/encode").glob("part_*.h5")):
        with h5py.File(path, "r") as h:
            assert h.attrs["complete"] and h.attrs["file_hashes_verified"]
            assert h.attrs["config_sha256"] == cfg_hash
            ids = h["roi_id"].asstr()[:]
            n = len(ids)
            assert h["mask"][:].all() and h["mask"].shape == (n, 25)
            for key in ["whole1280", "whole640", "whole320", "patches"]:
                assert h[key].shape == ((n, 25, 2048) if key == "patches" else (n, 2048))
                assert np.isfinite(h[key][:]).all()
            for offset, roi in enumerate(ids):
                index.append(dict(roi_id=roi, shard=path.name, offset=offset))
    frame = pd.DataFrame(index)
    assert len(frame) == 14401 and frame.roi_id.is_unique
    assert set(frame.roi_id) == set(rows().roi_id)
    frame.to_csv(ROOT / "artifacts/encode/index.csv", index=False)
    save_json(ROOT / "artifacts/encode/complete.json", dict(roi_count=len(frame),
              shards=frame.shard.nunique(), config_sha256=cfg_hash, all_file_hashes_verified=True))

if __name__ == "__main__": check_cache()
