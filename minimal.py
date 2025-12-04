#%%
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

device = "mps"
mean_fft3 = torch.load("tensors/mean_fft3.pt").to(device)/255.0
std_fft3 = torch.load("tensors/std_fft3.pt").to(device)/255.0

class SyntheticDistribution(nn.Module):
    def __init__(self, mean_fft3=mean_fft3, std_fft3=std_fft3):
        super().__init__()
        self.register_buffer('mean_fft3', mean_fft3)
        self.register_buffer('std_fft3', std_fft3)
    def nlog_prob(self, x):
        x = torch.fft.fftn(x)
        x = torch.abs(x)
        return (((x - self.mean_fft3) / self.std_fft3) ** 2).mean()
    def sample(self):
        sampled_fft3_abs = torch.abs(self.mean_fft3 + self.std_fft3 * torch.randn_like(self.std_fft3))
        sampled_fft3 = sampled_fft3_abs * torch.exp(1j * torch.rand_like(sampled_fft3_abs) * np.pi*2)
        video = torch.fft.ifftn(sampled_fft3).real
        return video

def visualize(video):
    return torch.round((video - video.min()) / (video.max() - video.min()) * 255.0).clip(0, 255).to(torch.uint8).cpu().numpy()
dist = SyntheticDistribution()
video = dist.sample().cpu()
vis_video = visualize(video)
fig, axs = plt.subplots(3, 10, figsize=(15, 5))
for i in range(3):
    for j in range(10):
        axs[i, j].imshow(vis_video[i * 10 + j], cmap='gray')
        axs[i, j].axis('off')
plt.suptitle("Original Video Frames")
plt.show()
#%%

S = 0.1 # Scale factor for sigma (relative to -1 to 1 grid)
class Kernel(nn.Module):
    def __init__(self, size=512):
        super().__init__()
        # Initialize logit to give a reasonable starting sigma (e.g., ~0.05)
        self.logit_sigma = nn.Parameter(torch.tensor([1.0])) 
        
        # Create grid centered at (0,0) ranging [-1, 1]
        sz = int(S*size)
        sz += 1 - sz % 2  # Ensure odd size for symmetry
        a = torch.linspace(-1, 1, sz)
        Y, X = torch.meshgrid(a, a, indexing='ij')
        self.register_buffer('grid', torch.stack([Y, X], dim=-1))
        
    @property
    def sigma(self):
        # Sigmoid ensures sigma is strictly positive and bounded by S
        return torch.sigmoid(self.logit_sigma) * S
        
    def get_kernel(self, sigma_val):
        # Gaussian formula
        # dist^2 = x^2 + y^2
        dist_sq = self.grid[..., 0] ** 2 + self.grid[..., 1] ** 2
        # Add epsilon to sigma to prevent division by zero
        safe_sigma = sigma_val + 1/self.grid.shape[1]
        blur_kernel = torch.exp(-dist_sq / (2 * safe_sigma ** 2))
        blur_kernel = blur_kernel / blur_kernel.sum()  # Normalize to sum=1
        return blur_kernel

    def forward(self):
        return self.get_kernel(self.sigma)
    
    def sample(self):
        # Sample a random sigma for generating ground truth
        rand_sigma = (torch.rand(1).to(self.grid.device)) * S # Random between 0.2*S and 0.8*S
        k = self.get_kernel(rand_sigma)
        return k, rand_sigma

def conv(img, k):
    """
    Args:
        img: (T, H, W)
        k: (H, W) - Spatial kernel centered at image center
    """
    # Conv using F.conv2d
    img = img.unsqueeze(1)  # (T, 1, H, W)
    k = k.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    convolved = F.conv2d(img, k, padding=k.shape[-1]//2)  # (T, 1, H, W)
    return convolved.squeeze(1)  # (T, H, W)

class BlindDeconvolution(nn.Module):
    def __init__(self):
        super().__init__()
        self.dist = SyntheticDistribution()
        self.register_buffer("gt_video", self.dist.sample().to(device))
        self.kernel = Kernel().to(device)
        k, s = self.kernel.sample()
        self.register_buffer("gt_kernel", k)
        self.register_buffer("gt_sigma", s)
        self.register_buffer("measurement", conv(self.gt_video, self.gt_kernel))
        self.estimate = torch.nn.Parameter(self.measurement.clone())
    def forward(self):
        k_est = self.kernel()
        x_hat = self.estimate
        y_hat = conv(x_hat, k_est)
        data_fidelity = F.mse_loss(y_hat, self.measurement)
        nlog_prior = self.dist.nlog_prob(x_hat)
        loss = data_fidelity + nlog_prior
        return loss, x_hat, k_est

#%%
torch.manual_seed(42)
model = BlindDeconvolution().to(device)
optimizer = torch.optim.Adam([
    {'params': [model.estimate], 'lr': 1e-1},
    {'params': model.kernel.parameters(), 'lr': 1e-3}
])
n_iters = 100
sigma_losses = []
image_losses = []
with tqdm(range(n_iters)) as pbar:
    for it in pbar:
        loss, x_hat, k_est = model()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        pbar.set_description(f"Loss: {loss.item():.4f}")
        curr_sigma = model.kernel.sigma.item()
        gt_sigma = model.gt_sigma.item()
        sigma_losses.append(abs(curr_sigma - gt_sigma))
        image_losses.append(F.mse_loss(x_hat, model.gt_video).item())
        if (it + 1) % 10 == 0:
            fig, axs = plt.subplots(1, 4, figsize=(20, 5))
            axs[0].imshow(k_est.cpu(), cmap='hot', vmin=0)
            axs[0].set_title("Estimated Kernel (abs)")
            axs[1].imshow(model.gt_kernel.cpu(), cmap='hot', vmin=0)
            axs[1].set_title(f"Ground Truth Kernel (Sigma: {model.gt_sigma.item():.4f})")
            axs[2].imshow(x_hat.detach().cpu()[0].clamp(0, 1), cmap='gray')
            axs[2].set_title("Estimated Frame 0")
            axs[3].imshow(model.measurement.cpu()[0].clamp(0, 1), cmap='gray')
            axs[3].set_title("Blurred Measurement Frame 0")
            for ax in axs: ax.axis('off')
            plt.show()
#%%
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(sigma_losses)
plt.title('Sigma Loss')
plt.subplot(1, 2, 2)
plt.plot(image_losses)
plt.title('Image Loss')
plt.show()
#%%