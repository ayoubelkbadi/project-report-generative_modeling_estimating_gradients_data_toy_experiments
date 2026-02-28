from torch.utils.data import Dataset
import torch
from torch.distributions import StudentT
import math


class StudentMixture2D_Finite(Dataset):
    def __init__(
        self,
        n_samples=10000,
        transform=None,
        seed=None,
        df=3.0,
        scale=1.0,
        probs=None,
        means=None,
    ):
        self.n_samples = n_samples
        self.transform = transform
        self.df = df
        self.scale = float(scale)

        if probs is None:
            probs = [1 / 5, 4 / 5]
        if means is None:
            means = [[0.0, 0.0], [10.0, 10.0]]

        self.probs = torch.as_tensor(probs, dtype=torch.float32).view(-1)
        self.probs = self.probs / self.probs.sum().clamp_min(1e-12)
        self.means = torch.as_tensor(means, dtype=torch.float32)
        if self.means.dim() != 2 or self.means.shape[1] != 2:
            raise ValueError(f"means must have shape (K, 2); got {tuple(self.means.shape)}")
        if self.probs.numel() != self.means.shape[0]:
            raise ValueError(f"probs length must match means rows; got {self.probs.numel()} vs {self.means.shape[0]}")

        self._use_gaussian = _is_infinite_df(self.df)
        self.data = self._generate_samples(n_samples, seed=seed)
    
    def _generate_samples(self, n_samples, seed=None):
        def _sample_once():
            comp_idxs = torch.multinomial(self.probs, n_samples, replacement=True)
            means = self.means[comp_idxs]

            if self._use_gaussian:
                noise = torch.randn(n_samples, 2) * self.scale
            else:
                student_dist = StudentT(df=float(self.df), loc=0.0, scale=self.scale)
                noise = student_dist.sample((n_samples, 2))
            return means + noise

        if seed is None:
            return _sample_once()

        # Keep dataset seeding isolated from the global RNG state.
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return _sample_once()
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        x = self.data[idx]
        if self.transform:
            x = self.transform(x)
        return x, 0


class StudentMixture2D_Online(Dataset):
    def __init__(self, n_samples=10000, transform=None, df=3.0, scale=1.0, probs=None, means=None):
        self.n_samples = n_samples
        self.transform = transform
        self.df = df
        self.scale = float(scale)
        
        if probs is None:
            probs = [1 / 5, 4 / 5]
        if means is None:
            means = [[0.0, 0.0], [10.0, 10.0]]

        self.probs = torch.as_tensor(probs, dtype=torch.float32).view(-1)
        self.probs = self.probs / self.probs.sum().clamp_min(1e-12)
        self.means = torch.as_tensor(means, dtype=torch.float32)
        if self.means.dim() != 2 or self.means.shape[1] != 2:
            raise ValueError(f"means must have shape (K, 2); got {tuple(self.means.shape)}")
        if self.probs.numel() != self.means.shape[0]:
            raise ValueError(f"probs length must match means rows; got {self.probs.numel()} vs {self.means.shape[0]}")

        self._use_gaussian = _is_infinite_df(self.df)
        self._student_dist = None
        if not self._use_gaussian:
            self._student_dist = StudentT(df=float(self.df), loc=0.0, scale=self.scale)
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, index):
        comp_idx = torch.multinomial(self.probs, 1).item()
        mean = self.means[comp_idx]

        if self._use_gaussian:
            noise = torch.randn(2) * self.scale
        else:
            noise = self._student_dist.sample((2,))
        sample = mean + noise
        
        if self.transform:
            sample = self.transform(sample)
        return sample, 0


def _is_infinite_df(df) -> bool:
    if df is None:
        return True
    if isinstance(df, str):
        s = df.strip().lower()
        if s in {"inf", "+inf", ".inf", "infty", "infinite"}:
            return True
        try:
            df = float(s)
        except ValueError:
            return False
    try:
        return math.isinf(float(df))
    except (TypeError, ValueError):
        return False
