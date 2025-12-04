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
mean_fft2 = torch.load("tensors/mean_fft2.pt").to(device)
std_fft2 = torch.load("tensors/std_fft2.pt").to(device)
video = torch.load(f"processed_videos/{video_name}")[:30].float().mean(1)  # (T, H, W)
# %%
#visualize the 30 frames of the video
fig, axs = plt.subplots(3, 10, figsize=(15, 5))
for i in range(3):
    for j in range(10):
        axs[i, j].imshow(video[i * 10 + j].cpu(), cmap='gray')
        axs[i, j].axis('off')
plt.suptitle("Original Video Frames")
plt.show()
# %%

class TVPrior(nn.Module):
    def __init__(self):
        super().__init__()
    def log_prob(self, x):
        # x shape: (T, H, W)
        dx = F.smooth_l1_loss(x[:, 1:, :], x[:, :-1, :], reduction='mean', beta=1e-1)
        dy = F.smooth_l1_loss(x[:, :, 1:], x[:, :, :-1], reduction='mean', beta=1e-1)
        # dt = F.smooth_l1_loss(x[1:, :, :], x[:-1, :, :], reduction='mean', beta=1e-1)
        tv = 0.5*dx + 0.5*dy #+ 0.8*dt
        return -tv
    
S = 0.1
class Kernel(nn.Module):
    def __init__(self, size=512):
        super().__init__()
        self.logit_sigma = nn.Parameter(torch.zeros(1))  # (H, W)
        a = torch.linspace(-1, 1, size)
        Y, X = torch.meshgrid(a, a, indexing='ij')
        torch.stack([Y, X], dim=-1)  # (1, H, W, 2)
        self.register_buffer('grid', torch.stack([Y, X], dim=-1))
    @property
    def sigma(self):
        return torch.sigmoid(self.logit_sigma)*S
    def forward(self):
        # Grid: (1, H, W, 2)
        # Centers : (N, 1, 1, 2)
        blur_kernel = torch.exp(-((self.grid[..., 0] ** 2 + self.grid[..., 1] ** 2) / (2 * (self.sigma+1/self.grid.shape[0]) ** 2)))  # (1, H, W)
        blur_kernel = blur_kernel / blur_kernel.sum()  # normalize
        return blur_kernel
    def sample(self):
        sigma = torch.rand(1)*S
        blur_kernel = torch.exp(-((self.grid[..., 0] ** 2 + self.grid[..., 1] ** 2) / (2 * (sigma+1/self.grid.shape[0]) ** 2)))  # (1, H, W)
        blur_kernel = blur_kernel / blur_kernel.sum()  # normalize
        return blur_kernel, sigma
    def init_to(self, target_sigma, noise=0.0):
        with torch.no_grad():
            self.logit_sigma.copy_(torch.logit((target_sigma/S + torch.rand_like(target_sigma)*noise).clip(0, 1)))
    
def conv(img, k):
    """
    Args:
        img: (T, H, W)
        k: (H, W) - Spatial kernel centered at (H//2, W//2)
    Returns:
        convolved: (T, H, W)
    """
    # 1. Shift kernel so the center pixel is at (0,0)
    # This is required so the image doesn't shift by H/2, W/2
    k_shifted = torch.fft.ifftshift(k)
    
    # 2. FFT
    k_f = torch.fft.fft2(k_shifted)      # (H, W)
    img_f = torch.fft.fft2(img)          # (T, H, W)
    
    # 3. Multiply (Convolution in time = Mult in freq)
    # Broadcasting (H,W) across (T,H,W) works automatically
    res_f = img_f * k_f
    
    # 4. Inverse FFT and take real part
    return torch.fft.ifft2(res_f).real

class BlindDeconv(nn.Module):
    def __init__(self, gt_video):
        super().__init__()
        self.register_buffer("gt_video", gt_video)  # (T, H, W) (30, 512, 512)
        self.T, self.H, self.W = gt_video.shape
        assert self.T == 30 and self.H == 512 and self.W == 512, "expected video shape (30, 512, 512)!"
        self.prior = TVPrior()
        self.kernel = Kernel(size=self.H)
        k, s = self.kernel.sample()
        self.register_buffer("gt_kernel", k)
        self.register_buffer("gt_sigma", s)
        self.register_buffer("measurement", conv(gt_video, self.gt_kernel))  # (T, H, W)
        self.register_buffer("fft_measurement", torch.fft.fft2(self.measurement))  # (T, H, W)
        
    def estimate(self, k_spatial=None):
        """
        Performs Wiener Deconvolution in Frequency Domain.
        Returns: Estimated Image X in Frequency Domain.
        """
        if k_spatial is None:
            k_spatial = self.kernel()  # (H, W)
        # 1. Prepare Kernel for FFT
        # IMPORTANT: Shift spatial kernel from center to (0,0) corner 
        # to avoid phase shift in the restored image.
        k_shifted = torch.fft.ifftshift(k_spatial) 
        K = torch.fft.fft2(k_shifted) # (1, H, W) Complex
        
        # 2. Prepare Signal-to-Noise Ratio (SNR) proxy
        # We use std_fft2^2 as the power spectral density of the signal (S_xx)
        # We assume a constant noise floor (noise_power).
        noise_power = 1e-3
        signal_power = std_fft2**2 + mean_fft2**2 + 1e-8
        
        # Wiener Filter: H* / (|H|^2 + Noise/Signal)
        # Broadcasting K (1, H, W) against Measurement (T, H, W)
        K_conj = torch.conj(K)
        denominator = (K.abs()**2) + (noise_power / signal_power)
        
        # 3. Apply Filter
        x_est_fft = (K_conj * self.fft_measurement) / denominator
        
        return torch.fft.ifft2(x_est_fft).real  # (T, H, W)
    
    def forward(self):
        # 1. Convolve video with kernel
        k = self.kernel()  # (H, W)
        x_hat = self.estimate(k)  # (T, H, W)
        y_hat = conv(x_hat, k)
        data_fidelity = (y_hat-self.measurement).pow(2).mean()
        log_prior = self.prior.log_prob(x_hat)
        loss = data_fidelity - log_prior/10 #+ self.kernel.loss()/1000
        return loss, x_hat, k

torch.manual_seed(1)
model = BlindDeconv(video).to(device)
# model.kernel.init_to(model.gt_sigma, noise=0)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

n_iters = 100
pbar = tqdm(range(n_iters))
#%%
gt_kernel = model.gt_kernel.detach()
image_losses = []
kernel_losses = []
for it in pbar:
    optimizer.zero_grad()
    loss, x_hat, k_est = model()
    loss.backward()

    optimizer.step()
    pbar.set_description(f"Loss: {loss.item():.4f}")
    
    k_est = k_est.detach()
    image_losses.append(F.mse_loss(x_hat, model.gt_video).item())
    kernel_losses.append(F.mse_loss(model.kernel.sigma, model.gt_sigma).item())
    
    if (it + 1) % 10 == 0:
        #visualize kernel and middle frame of estimated video and ground truth
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        
        axs[0].imshow(k_est.cpu(), cmap='hot', vmin=0)
        axs[0].set_title("Estimated Kernel (abs)")
        axs[1].imshow(gt_kernel.cpu(), cmap='hot', vmin=0)
        axs[1].set_title("Ground Truth Kernel (abs)")
        axs[2].imshow(torch.round(x_hat.detach().cpu()[15]).to(torch.uint8), cmap='gray')
        axs[2].set_title("Estimated Video Middle Frame")
        axs[3].imshow(video[15].cpu().clip(0, 255).to(torch.uint8), cmap='gray')
        axs[3].set_title("Ground Truth Middle Frame")
        for ax in axs:
            ax.axis('off')
        plt.show()
#%%
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(image_losses, label='Image MSE Loss')
plt.ylim(0, max(image_losses)*1.1)
# plt.yscale('log')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Losses over Iterations')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(kernel_losses, label='Kernel MSE Loss')
plt.ylim(0, max(kernel_losses)*1.1)
# plt.yscale('log')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.title('Losses over Iterations')
plt.legend()
plt.show()
# %%
