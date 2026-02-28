from torch.utils.data import Dataset
import torch

class Uniform1D_Finite(Dataset):
    def __init__(self, n_samples=10000, transform=None, seed=None):
        self.n_samples = n_samples
        self.transform = transform

        g = None
        if seed is not None:
            g = torch.Generator().manual_seed(seed)

        self.data = torch.rand(n_samples, 1, generator=g)

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = self.data[idx]
        if self.transform:
            x = self.transform(x)
        return x, 0


class Uniform1D_Online(Dataset):
    def __init__(self, n_samples=10000, transform=None):
        self.n_samples = n_samples
        self.transform = transform

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        sample = torch.rand(1)
        if self.transform:
            sample = self.transform(sample)
        return sample, 0
