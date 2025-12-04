#%%
import os
import numpy as np
from tqdm import tqdm
import torch
device = "mps"

ffts = []

video_paths = [os.path.join("processed_videos", f) for f in os.listdir("processed_videos")]
for video_path in tqdm(video_paths):
    frames = torch.load(video_path)[:30].float().mean(1).to(device)  # (T, H, W)
    T, H, W = frames.shape
    # Compute FFT for each frame and each channel
    fft_frames = torch.abs(torch.fft.fftn(frames))  # (T, H, W), complex64
    ffts.append(fft_frames)
#%%
ffts = torch.stack(ffts, dim=0)  # (N_videos, T, H, W)
mean_fft = ffts.mean(0)  # (T, H, W)
std_fft = ffts.std(0)  # (T, H, W)
#%%
#save mean and std fft as tensors
torch.save(mean_fft.cpu(), "tensors/mean_fft3.pt")
torch.save(std_fft.cpu(), "tensors/std_fft3.pt")
#%%
#sample videos using gaussian approx in freq domain
def sample():
    sampled_fft = mean_fft + std_fft * torch.randn_like(std_fft)
    sampled_frames = torch.fft.ifftn(sampled_fft).real  # (T, H, W)
    return sampled_frames
smp = torch.cat([sample() for _ in range(5)], dim=0)
smp = torch.round(smp.clamp(0, 256)).to(torch.uint8).cpu().numpy()  # (T, H, W)
import imageio.v3 as iio
iio.imwrite(
    "sampled_video.mp4",
    smp,
    fps=30,
    codec="libx264",     # standard H.264
    quality=8,           # 1 = best, 10 = worst; 8 is good
)
# %%
ffts = []

video_paths = [os.path.join("processed_videos", f) for f in os.listdir("processed_videos")]
for video_path in tqdm(video_paths):
    frames = torch.load(video_path)[:30].float().mean(1).to(device)  # (T, H, W)
    T, H, W = frames.shape
    # Compute FFT for each frame and each channel
    fft_frames = torch.abs(torch.fft.fft2(frames))  # (T, H, W), complex64
    ffts.append(fft_frames)
#%%
ffts = torch.cat(ffts, dim=0)  # (N_videos * T, H, W)
mean_fft = ffts.mean(0)  # (H, W)
std_fft = ffts.std(0)  # (H, W)
#%%
#save mean and std fft as tensors
torch.save(mean_fft.cpu(), "tensors/mean_fft2.pt")
torch.save(std_fft.cpu(), "tensors/std_fft2.pt")
# %%
