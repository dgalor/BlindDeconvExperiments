#%%
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

device = "mps"

def generate_pink_noise_2d(H, W, batch_size=1, alpha=1.0, device=device):
    """
    Generates 2D pink noise (1/f^alpha power spectrum).
    
    Args:
        H, W: Height and Width of the image
        batch_size: Number of images
        alpha: Spectral decay exponent (1.0 for pink noise)
    
    Returns:
        Tensor of shape (batch_size, 1, H, W)
    """
    # 1. Create Frequency Grid
    # rfftfreq for the last dimension (W), fftfreq for H
    fx = torch.fft.rfftfreq(W, device=device) # (W//2 + 1)
    fy = torch.fft.fftfreq(H, device=device)  # (H)
    
    # Create meshgrid of frequencies
    # shape: (H, W//2 + 1)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing='ij')
    
    # Calculate radial frequency f = sqrt(fx^2 + fy^2)
    f = torch.sqrt(fx_grid**2 + fy_grid**2)
    f[0, 0] = 1.0  # Avoid division by zero at DC
    
    # 2. Define Scaling 1/f^(alpha/2)
    scaling = 1.0 / (f ** (alpha / 2.0))
    scaling[0, 0] = 0.0  # Remove DC component
    
    # 3. Generate Random Phases
    # shape: (batch_size, H, W//2 + 1)
    # We generate complex normal noise
    real = torch.randn(batch_size, H, W // 2 + 1, device=device)
    imag = torch.randn(batch_size, H, W // 2 + 1, device=device)
    spectrum = (real + 1j * imag) * scaling.unsqueeze(0)
    
    # 4. Inverse FFT to get Spatial Domain
    # Use irfft2 for 2D real inverse FFT
    image = torch.fft.irfft2(spectrum, s=(H, W), dim=(-2, -1))
    
    # Normalize to unit std dev
    # Flatten spatial dims to calculate std
    std = image.view(batch_size, -1).std(dim=1).view(batch_size, 1, 1)
    image = image / (std + 1e-8)
    
    return image.unsqueeze(1) # (Batch, Channel, H, W)

def generate_gaussian_kernel_2d(sigma, kernel_size, device=device):
    """
    Generates a 2D Isotropic Gaussian kernel differentiably.
    """
    # Create coordinate grid centered at 0
    range_vec = torch.arange(kernel_size, device=device).float() - (kernel_size - 1) / 2
    y_grid, x_grid = torch.meshgrid(range_vec, range_vec, indexing='ij')
    
    # Calculate Gaussian: exp(-(x^2 + y^2) / (2*sigma^2))
    # We broadcast sigma: (B, 1, 1) against (K, K)
    sigma = sigma.view(-1, 1, 1)
    
    dist_sq = x_grid**2 + y_grid**2
    kernel = torch.exp(-dist_sq / (2 * (sigma**2 + 1e-6)))
    
    # Normalize to sum to 1 per kernel in batch
    kernel = kernel / (kernel.sum(dim=(1, 2), keepdim=True) + 1e-8)
    
    # Shape: (Batch, 1, K, K) for conv2d weights
    return kernel.unsqueeze(1)

class BlindDeconvolution2D(nn.Module):
    """
    Model for 2D Blind Deconvolution.
    Optimizes:
    1. Latent white noise driving force (filtered to be pink).
    2. Kernel sigma.
    """
    def __init__(self, measurements, kernel_size=15, height=128, width=128):
        super().__init__()
        self.num_measurements = measurements.shape[0]
        self.H = height
        self.W = width
        self.kernel_size = kernel_size
        
        # --- Learnable Parameters ---
        
        # 1. Latent White Noise (Spatial Domain)
        # Will be converted to Pink via spectral mask
        self.latent_white_noise = nn.Parameter(
            torch.randn(self.num_measurements, self.H, self.W) * 0.1
        )
        
        # 2. Kernel Width (Sigma)
        # Init in middle of expected range [1, 5]
        self.sigma = nn.Parameter(
            torch.ones(self.num_measurements, 1) * 2.5
        )

        # --- Precompute Spectral Scaling (Fixed) ---
        fx = torch.fft.rfftfreq(self.W)
        fy = torch.fft.fftfreq(self.H)
        fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing='ij')
        freqs = torch.sqrt(fx_grid**2 + fy_grid**2)
        freqs[0, 0] = 1.0 # Handle DC
        
        # Buffer so it moves to GPU automatically
        self.register_buffer('spectral_scaling', 1.0 / (freqs ** 0.5)) # alpha=1.0
        self.spectral_scaling[0, 0] = 0.0 # Remove DC

    def get_clean_signal(self):
        """
        Converts latent white noise -> 2D Pink Noise
        """
        # FFT2 of white noise
        spec = torch.fft.rfft2(self.latent_white_noise, dim=(-2, -1))
        
        # Apply 1/f scaling
        spec = spec * self.spectral_scaling.unsqueeze(0)
        
        # IFFT2
        img = torch.fft.irfft2(spec, s=(self.H, self.W), dim=(-2, -1))
        return img.unsqueeze(1) # (B, 1, H, W)

    def forward(self):
        # 1. Generate Signal Estimate
        x_est = self.get_clean_signal()
        
        # 2. Generate Kernel Estimates
        # Using the helper function, passing the batch of sigmas
        k_est = generate_gaussian_kernel_2d(self.sigma, self.kernel_size, device=self.sigma.device)
        # k_est shape: (B, 1, K, K)
        
        # 3. Convolve
        # Input: (1, B*C, H, W) -- we treat batch as channels for grouped conv
        # Weight: (B, 1, K, K)
        
        # Reshape input to (1, B, H, W)
        x_reshaped = x_est.view(1, self.num_measurements, self.H, self.W)
        
        pad = self.kernel_size // 2
        
        # Grouped convolution allows us to convolve each image in the batch 
        # with its specific corresponding kernel
        y_pred = F.conv2d(x_reshaped, k_est, padding=pad, groups=self.num_measurements)
        
        # Output: (1, B, H, W) -> (B, 1, H, W)
        return y_pred.permute(1, 0, 2, 3)

# --- Synthetic Data Generation ---

class SimulationDataset2D(torch.utils.data.Dataset):
    def __init__(self, H=128, W=128, num_samples=5, noise_std=0.01):
        super().__init__()
        self.H, self.W = H, W
        self.num_samples = num_samples
        
        # 1. Ground Truth Signals (2D Pink Noise)
        self.gt_signals = generate_pink_noise_2d(H, W, num_samples, device=device)
        
        # 2. Ground Truth Kernels (Random Sigmas [1.0, 5.0])
        # We use a smaller sigma range for 2D visual clarity
        self.gt_sigmas = torch.FloatTensor(num_samples).uniform_(1.0, 5.0).to(device)
        self.kernel_size = 21 
        
        self.measurements = []
        
        for i in range(num_samples):
            # Create kernel
            # Pass single sigma, get (1, 1, K, K)
            k = generate_gaussian_kernel_2d(self.gt_sigmas[i], self.kernel_size, device=device)
            
            # Convolve
            sig = self.gt_signals[i:i+1] # (1, 1, H, W)
            m = F.conv2d(sig, k, padding=self.kernel_size//2)
            
            # Add Observation Noise
            m = m + torch.randn_like(m) * noise_std
            
            self.measurements.append(m)
            
        self.measurements = torch.cat(self.measurements, dim=0)

    def __len__(self):
        return self.num_samples

# --- Main Execution Block ---

# 1. Setup Data
H, W = 128, 128
num_measurements = 4 # Keep small for visualization
dataset = SimulationDataset2D(H=H, W=W, num_samples=num_measurements, noise_std=0.01)

obs_batch = dataset.measurements # (B, 1, H, W)
gt_sigmas = dataset.gt_sigmas
gt_signals = dataset.gt_signals

print(f"Ground Truth Sigmas: {gt_sigmas.cpu().numpy()}")

# 2. Setup Model
model = BlindDeconvolution2D(obs_batch, kernel_size=21, height=H, width=W)
model.to(device)
# 3. Setup Optimizer
optimizer = optim.Adam([
    {'params': model.latent_white_noise, 'lr': 0.1}, 
    {'params': model.sigma, 'lr': 0.01}
])

# 4. Training Loop
print("\nStarting 2D Gradient Descent Deconvolution...")
num_steps = 10000 # 2D converges slightly slower, but 3k is usually enough for demo

losses = []
sigma_history = []

for step in range(num_steps):
    optimizer.zero_grad()
    
    pred = model()
    
    loss = F.mse_loss(pred, obs_batch)
    
    loss.backward()
    optimizer.step()
    
    # Project Sigmas [1.0, 5.0]
    model.sigma.data.clamp_(1.0, 5.0)
    
    losses.append(loss.item())
    sigma_history.append(model.sigma.cpu().detach().clone().numpy().flatten())
    
    if step % 200 == 0:
        print(f"Step {step}: Loss {loss.item():.6f}")
#%%
# 5. Results & Visualization
print("\nFinal Estimation:")
est_sigmas = model.sigma.cpu().detach().view(-1).numpy()
print(f"GT Sigmas:  {gt_sigmas.cpu().numpy()}")
print(f"Est Sigmas: {est_sigmas}")
print(f"Sigma AE:   {np.abs(gt_sigmas.cpu().numpy() - est_sigmas)}")

est_signals = model.get_clean_signal().cpu().detach()

# Generate estimated kernels for viz
est_kernels = generate_gaussian_kernel_2d(model.sigma.detach(), model.kernel_size).squeeze(1).cpu().numpy()

# Generate GT kernels for viz
gt_kernels_viz = []
for i in range(num_measurements):
    k = generate_gaussian_kernel_2d(gt_sigmas[i], model.kernel_size, device=gt_sigmas.device)
    gt_kernels_viz.append(k.squeeze().cpu().numpy())
gt_kernels_viz = np.array(gt_kernels_viz)

# Visualization
fig, axes = plt.subplots(num_measurements, 5, figsize=(20, 4*num_measurements))
fig.suptitle("2D Blind Deconvolution Results (Pink Noise Prior)")

sigma_history = np.array(sigma_history)

for i in range(num_measurements):
    # 1. Ground Truth Signal
    ax = axes[i, 0] if num_measurements > 1 else axes[0]
    im = ax.imshow(gt_signals[i, 0].cpu().numpy(), cmap='inferno')
    ax.set_title("GT Signal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')

    # 2. Measurement (Blurry)
    ax = axes[i, 1] if num_measurements > 1 else axes[1]
    im = ax.imshow(obs_batch[i, 0].cpu().numpy(), cmap='inferno')
    ax.set_title(f"Measurement\n(GT $\sigma$={gt_sigmas[i]:.2f})")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')

    # 3. Recovered Signal
    ax = axes[i, 2] if num_measurements > 1 else axes[2]
    im = ax.imshow(est_signals[i, 0].cpu().numpy(), cmap='inferno')
    ax.set_title(f"Recovered Signal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.axis('off')

    # 4. Kernels (GT vs Est) - Zoomed in
    ax = axes[i, 3] if num_measurements > 1 else axes[3]
    # Stitch kernels side by side
    k_viz = np.concatenate([gt_kernels_viz[i], est_kernels[i]], axis=1)
    im = ax.imshow(k_viz, cmap='viridis')
    ax.set_title(f"Kernels: GT | Est\nEst $\sigma$={est_sigmas[i]:.2f}")
    ax.axis('off')

    # 5. Convergence
    ax = axes[i, 4] if num_measurements > 1 else axes[4]
    ax.plot(sigma_history[:, i], label='Est Sigma')
    ax.axhline(y=gt_sigmas[i].item(), color='r', linestyle='--', label='GT')
    ax.set_ylim(0, 6)
    ax.set_title("Sigma Convergence")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
#%%