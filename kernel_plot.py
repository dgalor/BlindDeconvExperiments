#%%
import torch.nn as nn
import torch
import matplotlib.pyplot as plt

class Kernel(nn.Module):
    def __init__(self, n_deltas=2, size=512, sigma=0.01):
        super().__init__()
        self.n_deltas = n_deltas
        self.centers = nn.Parameter((torch.rand(n_deltas, 1, 1, 2)-0.5))
        self.centers.data = self.centers.data - self.centers.data.mean(0, keepdim=True)
        self.sigma = sigma

        a = torch.linspace(-1, 1, size)
        Y, X = torch.meshgrid(a, a, indexing='ij')
        torch.stack([Y, X], dim=-1)[None]  # (1, H, W, 2)
        self.register_buffer('grid', torch.stack([Y, X], dim=-1)[None])
    def forward(self):
        # Grid: (1, H, W, 2)
        # Centers : (N, 1, 1, 2)
        centers = self.centers #- self.centers.mean(0, keepdim=True)
        squared_dist = torch.sum((self.grid - centers) ** 2, dim=-1)
        gaussian_kernels = torch.exp(-squared_dist / (2 * (self.sigma ** 2)))
        kernel = gaussian_kernels.sum(dim=0)
        kernel = kernel / kernel.sum()
        return kernel
    def plot(self):
        kernel = self().detach().cpu().numpy()
        plt.imshow(kernel, cmap='hot')
        plt.colorbar()
        plt.title("Kernel Visualization")
        plt.show()

ns = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
ss = [0.01, 0.02, 0.04, 0.08]
nrows, ncols = len(ss), len(ns)
plt.figure(figsize=(ncols*3, nrows*3))
for i, n in enumerate(ns):
    torch.manual_seed(42)
    
    for j, sigma in enumerate(ss):
        
        k = Kernel(n_deltas=n, sigma=sigma)().detach().cpu().numpy()
        plt.subplot(nrows, ncols, j*ncols+i+1)
        plt.imshow(k, cmap='hot')
        plt.axis("off")
plt.tight_layout()
# %%
