import h5py
import pandas as pd
import torch
from torch.utils.data import Dataset

from common import ROOT, rows


class Bags(Dataset):
    def __init__(self, split="train"):
        index = pd.read_csv(ROOT / "artifacts/encode/index.csv")
        manifest = rows()
        self.index = index.merge(manifest[["roi_id", "split"]], on="roi_id", validate="one_to_one")
        self.index = self.index[self.index.split == split].reset_index(drop=True)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        row = self.index.iloc[i]
        with h5py.File(ROOT / "artifacts/encode" / row.shard, "r") as h:
            j = int(row.offset)
            return (torch.from_numpy(h["patches"][j]), torch.from_numpy(h["mask"][j]),
                    int(h["label"][j]), row.roi_id, torch.from_numpy(h["coords"][j]))
