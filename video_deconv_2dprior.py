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
video = torch.load(f"processed_videos/{video_name}")[:30].float().mean(1).to(device)  # (T, H, W)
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
class Video2DPrior(nn.Module):
    def __init__(self, mean_fft2=mean_fft2, std_fft2=std_fft2):
        super().__init__()
        self.register_buffer('mean_fft2', mean_fft2)
        self.register_buffer('std_fft2', std_fft2.clamp(min=1e-6)) 
    # def score(self, img_batch_fft2_abs):
    #     score = - (img_batch_fft2_abs - self.mean_fft2) / (self.std_fft2 ** 2)  # (B, T, H, W)
    #     return score
    def log_prob(self, img_batch_fft2):
        img_batch_fft2_abs = torch.abs(img_batch_fft2)
        log_p = - (((img_batch_fft2_abs - self.mean_fft2) / self.std_fft2) ** 2).mean() #*0.5
        return log_p
    def sample(self, N=30):
        sampled_fft = self.mean_fft2 + self.std_fft2 * torch.randn((N, self.mean_fft2.shape[-2], self.mean_fft2.shape[-1]), device=self.mean_fft2.device)
        return sampled_fft

class TVPrior(nn.Module):
    def __init__(self):
        super().__init__()
    def log_prob(self, x):
        # x shape: (T, H, W)
        dx = F.smooth_l1_loss(x[:, 1:, :], x[:, :-1, :], reduction='mean', beta=1e-1)
        dy = F.smooth_l1_loss(x[:, :, 1:], x[:, :, :-1], reduction='mean', beta=1e-1)
        tv = (dx + dy)/2
        return -tv
    
class Kernel(nn.Module):
    def __init__(self, n_deltas=2, size=512, sigma=0.01):
        super().__init__()
        self.n_deltas = n_deltas
        self.centers = nn.Parameter((torch.rand(n_deltas, 1, 1, 2)-0.5)/2)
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
# def conv(img, k):
#     #img shape : (T, H, W)
#     #k shape : (H, W) use conv2d
#     return F.conv2d(img[:, None :, :], k[None, None, :, :], padding='same')[:, 0]

def conv(img, k):
    #img shape : (T, H, W)
    #k shape : (H, W) use fft2
    img_fft = torch.fft.fft2(img)  # (T, H, W), complex64
    k_fft = torch.fft.fft2(torch.fft.ifftshift(k))  # (H, W), complex64
    conv_fft = img_fft * k_fft[None, :, :]  # (T, H, W), complex64
    conv_img = torch.fft.ifft2(conv_fft).real.clip(0, 255.0)  # (T, H, W)
    return conv_img

class BlindDeconv(nn.Module):
    def __init__(self, measurement):
        super().__init__()
        self.register_buffer("measurement", measurement)  # (T, H, W) (30, 512, 512)
        self.T, self.H, self.W = measurement.shape
        assert self.T == 30 and self.H == 512 and self.W == 512, "expected video shape (30, 512, 512)!"
        self.prior = TVPrior()
        self.kernel = Kernel(size=self.H, sigma=0.1)
        self.estimate = nn.Parameter(measurement.clip(0.0, 255.0))  # (T, H, W), complex64
    
    def forward(self):
        # 1. Convolve video with kernel
        k = self.kernel()  # (H, W)
        est_conv = conv(self.estimate, k)  # (T, H, W)
        data_fidelity = (est_conv-self.measurement).pow(2).mean()
        log_prior = self.prior.log_prob(self.estimate)
        loss = data_fidelity - log_prior
        return loss, est_conv, k
gt_kernel_ = Kernel(size=512).to(device)
gt_kernel_.plot()
gt_kernel = gt_kernel_().detach()
gt_video = video
gt_video, gt_kernel = gt_video.to(device), gt_kernel.to(device)
measurement = conv(gt_video, gt_kernel)  # (T, H, W)
# measurement = torch.fft.fft2(gt_video) * torch.fft.fft2(torch.fft.ifftshift(gt_kernel))[None, :, :] # (T, H, W)
model = BlindDeconv(measurement).to(device)
model.kernel.centers.data = gt_kernel_.centers.data
model.kernel.sigma = gt_kernel_.sigma
# model.estimate.data = gt_video
model.kernel.plot()
#set lr for "estimate" to be 1e-1
#and for kernel to be 1e-2
optimizer = torch.optim.Adam([
    # Wrap single parameters in a list [...]
    
    {'params': [model.estimate], 'lr': 1e-1}, 
    {'params': model.kernel.parameters(), 'lr': 1e-3}
], lr=1e-2)
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

n_iters = 5000
pbar = tqdm(range(n_iters))
#%%
for it in pbar:
    model.kernel.sigma = max(0.01, 0.1 * (1 - it / (n_iters/3)))  # anneal sigma
    optimizer.zero_grad()
    loss, est_conv, k_est = model()
    loss.backward()
    #add noise to gradients of estimate
    with torch.no_grad():
        model.estimate.grad += torch.randn_like(model.estimate) * (max(0.01, 0.1 * (1 - it / (n_iters/3)))-0.01)
        model.kernel.centers.grad += torch.randn_like(model.kernel.centers) * (max(0.01, 0.1 * (1 - it / (n_iters/3)))-0.01)
    optimizer.step()
    pbar.set_description(f"Loss: {loss.item():.4f}")
    if (it + 1) % 10 == 0:
        #visualize kernel estimate
        model.kernel.sigma = 0.01
        # model.kernel.plot()
        
        #visualize kernel and middle frame of estimated video and ground truth
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        axs[0].imshow(k_est.detach().cpu(), cmap='hot')
        axs[0].set_title("Estimated Kernel")
        axs[1].imshow(torch.round(model.estimate.detach().cpu()[15].clip(0, 255)).to(torch.uint8), cmap='gray')
        axs[1].set_title("Estimated Video Middle Frame")
        axs[2].imshow(gt_video.detach().cpu()[15].clip(0, 255).to(torch.uint8), cmap='gray')
        axs[2].set_title("Ground Truth Middle Frame")
        for ax in axs:
            ax.axis('off')
        plt.show()
# %%
