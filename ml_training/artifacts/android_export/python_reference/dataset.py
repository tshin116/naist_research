import numpy as np, torch
from torch.utils.data import Dataset
class WindowDataset(Dataset):
    def __init__(self, x,y,metadata, mean, std, return_metadata=False):
        self.x=np.asarray(x,dtype=np.float32); self.y=np.asarray(y,dtype=np.int64); self.metadata=metadata; self.mean=np.asarray(mean,dtype=np.float32)[:,None]; self.std=np.asarray(std,dtype=np.float32)[:,None]; self.return_metadata=return_metadata
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        x=torch.from_numpy((self.x[i]-self.mean)/self.std); y=torch.tensor(self.y[i],dtype=torch.long)
        return (x,y,self.metadata[i]) if self.return_metadata else (x,y)
