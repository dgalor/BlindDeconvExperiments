#%%
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
device = "mps"
#load mean and std fft2
video_name = "SDR_Animal_ioxo.mp4.pt"
video = torch.load(f"processed_videos/{video_name}")[:30].float().mean(1)/255.0  # (T, H, W)
# %%
# Visualize original frames
fig, axs = plt.subplots(1, 5, figsize=(15, 3))
for i in range(5):
    axs[i].imshow(video[i].cpu(), cmap='gray', vmin=0, vmax=1)
    axs[i].axis('off')
plt.suptitle("Original/GT Video Frames (0-1 Range)")
plt.show()
# %%

class TVPrior(nn.Module):
    def nlog_prob(self, x):
        # x shape: (T, H, W)
        # Total Variation Loss (smoothness prior)
        # dx = torch.abs(x[:, :, 1:] - x[:, :, :-1]).mean()
        dx = F.smooth_l1_loss(x[:, :, 1:], x[:, :, :-1], reduction='mean', beta=1e-2)
        dy = F.smooth_l1_loss(x[:, 1:, :], x[:, :-1, :], reduction='mean', beta=1e-2)
        tv = dx + dy
        return tv # Return negative because we want to maximize probability (minimize TV)
    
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

class BlindDeconv(nn.Module):
    def __init__(self, gt_video):
        super().__init__()
        self.register_buffer("gt_video", gt_video)
        self.T, self.H, self.W = gt_video.shape
        
        self.prior = TVPrior()
        self.kernel = Kernel(size=self.H).to(device)
        
        # Generate the specific ground truth blur for this run
        k_gt, s_gt = self.kernel.sample()
        self.register_buffer("gt_kernel", k_gt)
        self.register_buffer("gt_sigma", s_gt)
        
        # Create the blurred measurement
        self.register_buffer("measurement", conv(gt_video, self.gt_kernel))
        
        # Power Spectral Density estimates for Wiener Filter
        # Using the blurred measurement for signal power is a robust "blind" approximation
        self.estimate = torch.nn.Parameter(self.measurement.clone())
    
    def forward(self):
        # 1. Get current kernel estimate
        k_est = self.kernel()
        
        # 2. Estimate Image (Wiener Step)
        x_hat = self.estimate
        
        # 3. Calculate Loss
        # CRITICAL: We want to find k such that Conv(Wiener(y, k), k) == y
        # But simply backpropping creates circular logic.
        # We split the objective:
        
        # A. Data Fidelity: Does the estimated image re-blur to the measurement?
        # We detach x_hat here so we optimize k to match measurement, 
        # not optimize k to cheat the Wiener filter.
        y_hat = conv(x_hat, k_est)
        data_fidelity = F.mse_loss(y_hat, self.measurement)
        
        # B. Prior: Is the estimated image smooth?
        # Here we allow gradients through x_hat to push k towards sigmas 
        # that produce smooth Wiener results (avoiding ringing).
        log_prior = self.prior.nlog_prob(x_hat)
        
        # Combine
        # maximize log_prior => minimize -log_prior
        loss = data_fidelity - (log_prior * 0.005) 
        
        return loss, x_hat, k_est
#%%
# Setup Model
torch.manual_seed(42)
model = BlindDeconv(video.to(device)).to(device)

print(f"Ground Truth Sigma: {model.gt_sigma.item():.5f}")

optimizer = torch.optim.Adam(model.parameters(), lr=0.01) # Increased LR slightly

n_iters = 200
pbar = tqdm(range(n_iters))

gt_kernel = model.gt_kernel.detach()
image_losses = []
kernel_losses = []
sigma_history = []
#%%
for it in pbar:
    optimizer.zero_grad()
    loss, x_hat, k_est = model()
    loss.backward()
    optimizer.step()
    
    # Logging
    curr_sigma = model.kernel.sigma.item()
    pbar.set_description(f"Loss: {loss.item():.4f} | Sigma: {curr_sigma:.4f}")
    
    image_losses.append(F.mse_loss(x_hat, model.gt_video).item())
    kernel_losses.append(F.mse_loss(k_est, gt_kernel).item()) # Compare kernels, not just sigma
    sigma_history.append(curr_sigma)
    
    if (it + 1) % 20 == 0:
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        
        # Visualize Kernels (Crop to center for visibility)
        center = 512 // 2
        span = 40
        axs[0].imshow(k_est.detach().cpu()[center-span:center+span, center-span:center+span], cmap='hot')
        axs[0].set_title(f"Est Kernel (Sigma: {curr_sigma:.4f})")
        
        axs[1].imshow(gt_kernel.cpu()[center-span:center+span, center-span:center+span], cmap='hot')
        axs[1].set_title(f"GT Kernel (Sigma: {model.gt_sigma.item():.4f})")
        
        # Visualize Images (Clamp 0-1)
        axs[2].imshow(x_hat.detach().cpu()[0].clamp(0, 1), cmap='gray')
        axs[2].set_title("Estimated Frame 0")
        
        axs[3].imshow(model.measurement.cpu()[0].clamp(0, 1), cmap='gray')
        axs[3].set_title("Blurred Measurement Frame 0")
        
        for ax in axs: ax.axis('off')
        plt.show()

#%%
plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.plot(image_losses)
plt.title('Image Reconstruction MSE')
plt.subplot(1, 3, 2)
plt.plot(kernel_losses)
plt.title('Kernel MSE')
plt.subplot(1, 3, 3)
plt.plot(sigma_history, label='Estimated')
plt.axhline(model.gt_sigma.item(), color='r', linestyle='--', label='GT')
plt.title('Sigma Parameter Convergence')
plt.legend()
plt.show()
#%%