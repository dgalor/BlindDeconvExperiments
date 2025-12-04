#%%
# gs://shorts-hdr-dataset/videos/sdr/
import os
import torchcodec
from tqdm import tqdm
import torch
import matplotlib.pyplot as plt
video_dir = "downloaded_videos/"
from torchcodec.decoders import VideoDecoder


device = "cpu"  # or e.g. "cuda" !

def get_video(video_path):
    decoder = VideoDecoder(video_path, device=device)
    fps = decoder.metadata.average_fps
    assert round(fps) == 30, "expected 30 fps video!"
    duration = decoder.metadata.duration_seconds
    #get center 1s
    center_seconds = duration / 2
    s, e = center_seconds - 0.5, center_seconds + 0.5
    assert s >= 0 and e <= duration, "video too short!"
    s, e = round(s*fps), round(e*fps)
    frames = decoder[s:e]  # (T, C, H, W), float32 in 0..1
    #get center 512x512 crop
    c1, c2 = frames.data.shape[2] // 2, frames.data.shape[3] // 2
    s1, e1 = c1 - 256, c1 + 256
    s2, e2 = c2 - 256, c2 + 256
    crop_frames = frames.data[:, :, s1:e1, s2:e2]
    return crop_frames

videos = [os.path.join(video_dir, f) for f in os.listdir(video_dir)]
for video_path in tqdm(videos):
    frames = get_video(video_path)
    print(f"video: {video_path}, frames shape: {frames.shape}")
    #save frames as a tensor
    out_path = os.path.join("processed_videos", os.path.basename(video_path) + ".pt")
    torch.save(frames, out_path)
#%%
#load all processed videos and create a new video with all of them concatenated
import imageio.v3 as iio

# Load your final tensor
video_paths = [os.path.join("processed_videos", f) for f in os.listdir("processed_videos")]
video = torch.cat([torch.load(p) for p in video_paths], dim=0)  # (T, C, H, W)
# Convert to uint8 numpy (TorchCodec outputs float 0..1 or int depending on mode)
if video.dtype == torch.float32 or video.dtype == torch.float16:
    video = (video.clamp(0, 1) * 255).byte()

# (T, C, H, W) → (T, H, W, C)
video_np = video.permute(0, 2, 3, 1).cpu().numpy()

# Write to mp4 using imageio + ffmpeg
iio.imwrite(
    "all_videos_concatenated.mp4",
    video_np,
    fps=30,
    codec="libx264",     # standard H.264
    quality=8,           # 1 = best, 10 = worst; 8 is good
)

print("Saved to all_videos_concatenated.mp4")
# %%
