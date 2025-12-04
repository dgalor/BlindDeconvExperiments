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
        dt = F.smooth_l1_loss(x[1:, :, :], x[:-1, :, :], reduction='mean', beta=1e-1)
        tv = 0.1*dx + 0.1*dy + 0.8*dt
        return -tv
    
M = 1e-1
class Kernel(nn.Module):
    def __init__(self, size=512):
        super().__init__()
        self.phases = nn.Parameter(torch.randn(size, size))  # (H, W)
    def forward(self):
        # Grid: (1, H, W, 2)
        # Centers : (N, 1, 1, 2)
        phases = torch.sigmoid(self.phases) * np.pi*M  # (H, W)
        mask = torch.exp(1j * phases)  # (H, W), complex64
        return mask
    def sample(self):
        return torch.exp(1j * torch.round(torch.rand_like(self.phases)) * np.pi*M)
    def loss(self):
        p = torch.sigmoid(self.phases)
        p = p*(1 - p)
        return p.mean()
    def init_to(self, k_target, noise=0.0):
        with torch.no_grad():
            phases = torch.abs(torch.angle(k_target)) # -pi .. pi
            phases = phases / (np.pi*M)  # 0..1
            phases = (phases + torch.rand_like(self.phases) * noise).clip(0, 1)
            self.phases.copy_(torch.logit(phases))
    
def conv(img, k_fft):
    #img shape : (T, H, W)
    #k shape : (H, W) use fft2
    img_fft = torch.fft.fft2(img)  # (T, H, W), complex64
    conv_fft = img_fft * k_fft[None, :, :]  # (T, H, W), complex64
    conv_img = torch.fft.ifft2(conv_fft).real.clip(0, 255.0)  # (T, H, W)
    return conv_img

class BlindDeconv(nn.Module):
    def __init__(self, gt_video):
        super().__init__()
        self.register_buffer("gt_video", gt_video)  # (T, H, W) (30, 512, 512)
        self.register_buffer("fft_gt_video", torch.fft.fft2(gt_video))  # (T, H, W)
        self.T, self.H, self.W = gt_video.shape
        assert self.T == 30 and self.H == 512 and self.W == 512, "expected video shape (30, 512, 512)!"
        self.prior = TVPrior()
        self.kernel = Kernel(size=self.H)
        self.register_buffer("gt_kernel", self.kernel.sample())
        self.register_buffer("fft_measurement", self.fft_gt_video*self.gt_kernel)
        self.register_buffer("measurement", torch.fft.ifft2(self.fft_measurement).real.clip(0, 255.0))  # (T, H, W)
        
    def estimate(self, k=None):
        # estimate video in spatial domain
        if k is None:
            k = self.kernel()  # (H, W)
        ft = self.fft_measurement / k  # (T, H, W)
        return ft  # (T, H, W)
    
    def forward(self):
        # 1. Convolve video with kernel
        k = self.kernel()  # (H, W)
        x_hat = self.estimate(k)  # (T, H, W)
        y_hat = x_hat * k  # (T, H, W)
        x_hat = torch.fft.ifft2(x_hat).real
        data_fidelity = torch.abs(y_hat-self.fft_measurement).pow(2).mean()
        log_prior = self.prior.log_prob(x_hat)
        loss = data_fidelity - log_prior/10 #+ self.kernel.loss()/1000
        return loss, x_hat, k
    
model = BlindDeconv(video).to(device)
model.kernel.init_to(model.gt_kernel, noise=0.1)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

n_iters = 100
pbar = tqdm(range(n_iters))
#%%
gt_kernel = model.gt_kernel.detach().angle().abs()
image_losses = []
kernel_losses = []
for it in pbar:
    optimizer.zero_grad()
    loss, x_hat, k_est = model()
    loss.backward()

    optimizer.step()
    pbar.set_description(f"Loss: {loss.item():.4f}")
    
    k_est = k_est.detach().angle().abs()
    image_losses.append(F.mse_loss(x_hat, model.gt_video).item())
    kernel_losses.append(F.mse_loss(k_est, gt_kernel).item())
    
    if (it + 1) % 100 == 0:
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
