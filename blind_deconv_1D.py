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

def generate_pink_noise(N, batch_size=1, alpha=1.0, device='cpu'):
    """
    Generates 1D pink noise (1/f^alpha power spectrum).
    
    Args:
        N: Length of the signal
        batch_size: Number of signals
        alpha: Spectral decay exponent (1.0 for pink noise)
    
    Returns:
        Tensor of shape (batch_size, 1, N)
    """
    # Define frequency components
    if N % 2 == 0:
        num_freqs = N // 2 + 1
    else:
        num_freqs = (N + 1) // 2
        
    f = torch.arange(num_freqs, device=device).float()
    f[0] = 1.0  # Avoid division by zero at DC, will set DC to 0 later
    
    # Amplitude spectrum is 1/sqrt(f^alpha) => 1/f^(alpha/2)
    scaling = 1.0 / (f ** (alpha / 2.0))
    scaling[0] = 0.0  # Remove DC component (mean 0)
    
    # Generate random phases and magnitudes via complex normal
    # We generate white noise in frequency domain and scale it
    real = torch.randn(batch_size, num_freqs, device=device)
    imag = torch.randn(batch_size, num_freqs, device=device)
    
    # Construct spectrum
    spectrum = (real + 1j * imag) * scaling.unsqueeze(0)
    
    # Inverse FFT to get time domain signal
    signal = torch.fft.irfft(spectrum, n=N, dim=1)
    
    # Normalize to unit std dev for consistency
    signal = signal / (signal.std(dim=1, keepdim=True) + 1e-8)
    
    return signal.unsqueeze(1) # (Batch, Channel, Length)

def generate_gaussian_kernel(sigma, kernel_size, device='cpu'):
    """
    Generates a 1D Gaussian kernel differentiably.
    """
    # Create coordinate grid centered at 0
    coords = torch.arange(kernel_size, device=device).float() - (kernel_size - 1) / 2
    
    # Calculate Gaussian: exp(-x^2 / (2*sigma^2))
    # Add epsilon to sigma to prevent div by zero
    kernel = torch.exp(-coords**2 / (2 * (sigma**2 + 1e-6)))
    
    # Normalize to sum to 1 (energy conservation)
    kernel = kernel / (kernel.sum() + 1e-8)
    
    return kernel.view(1, 1, -1) # (Out, In, Length)

class BlindDeconvolution1D(nn.Module):
    """
    Model for Blind Deconvolution.
    Optimizes:
    1. The latent driving white noise (which becomes pink noise via filter)
    2. The kernel sigma
    """
    def __init__(self, measurements, kernel_size=31, signal_len=1000):
        super().__init__()
        self.num_measurements = measurements.shape[0]
        self.signal_len = signal_len
        self.kernel_size = kernel_size
        
        # --- Learnable Parameters ---
        
        # 1. Latent Signal: Instead of optimizing the signal directly (which makes 
        # enforcing 1/f hard), we optimize the 'white noise' driver. 
        # We will filter this on-the-fly to ensure it is always pink.
        # Initialize with the observations (whitened) or just random noise.
        self.latent_white_noise = nn.Parameter(
            torch.randn(self.num_measurements, signal_len) * 0.1
        )
        
        # 2. Kernel Width: Prior says uniform 1px to 10px. 
        # We initialize it in the middle (5.5).
        # We handle the [1, 10] constraint via clamping in the training loop.
        self.sigma = nn.Parameter(
            torch.ones(self.num_measurements, 1) * 5.5
        )

        # Precompute the Pink Noise coloring filter (1/f scaling)
        # We do this so we don't have to recompute frequencies every pass
        freqs = torch.fft.rfftfreq(signal_len)
        freqs[0] = 1.0 # Handle DC
        self.register_buffer('spectral_scaling', 1.0 / (freqs ** 0.5))
        self.spectral_scaling[0] = 0.0 # Remove DC

    def get_clean_signal(self):
        """
        Converts the latent white noise parameter into the estimated 
        pink noise signal.
        """
        # FFT of white noise
        spec = torch.fft.rfft(self.latent_white_noise, dim=1)
        
        # Apply 1/f scaling (Pink Noise Prior enforcement)
        spec = spec * self.spectral_scaling.unsqueeze(0)
        
        # IFFT
        signal = torch.fft.irfft(spec, n=self.signal_len, dim=1)
        return signal.unsqueeze(1) # (B, 1, L)

    def forward(self):
        # 1. Generate Signal Estimate
        x_est = self.get_clean_signal()
        
        # 2. Generate Kernel Estimates per measurement
        # We iterate to generate kernels individually since sigma varies per sample
        # (Or we can do batched generation if we broadcast carefully)
        
        # Batched Gaussian generation
        t = torch.arange(self.kernel_size, device=self.sigma.device).float() 
        t = t - (self.kernel_size - 1) / 2
        t = t.view(1, -1) # (1, K)
        
        sigmas = self.sigma # (B, 1)
        k_est = torch.exp(-t**2 / (2 * sigmas**2))
        k_est = k_est / (k_est.sum(dim=1, keepdim=True) + 1e-8)
        k_est = k_est.unsqueeze(1) # (B, 1, K)
        
        # 3. Convolve
        # Since each batch item has its own kernel, we use groups=batch_size
        # Reshape for grouped convolution:
        # Input: (1, B, L)
        # Weight: (B, 1, K)
        x_reshaped = x_est.view(1, self.num_measurements, self.signal_len)
        
        # We use padding='same' logic. 
        pad = self.kernel_size // 2
        y_pred = F.conv1d(x_reshaped, k_est, padding=pad, groups=self.num_measurements)
        
        # Output shape: (1, B, L) -> (B, 1, L)
        return y_pred.permute(1, 0, 2)

# --- Synthetic Data Generation ---

class SimulationDataset(torch.utils.data.Dataset):
    def __init__(self, N=1000, num_samples=5, noise_std=0.01):
        super().__init__()
        self.N = N
        self.num_samples = num_samples
        
        # 1. Ground Truth Signals (Pink Noise)
        self.gt_signals = generate_pink_noise(N, num_samples)
        
        # 2. Ground Truth Kernels (Random Sigmas [1, 10])
        self.gt_sigmas = torch.FloatTensor(num_samples).uniform_(1.0, 10.0)
        self.kernel_size = 41 # Sufficiently large for sigma=10
        
        self.measurements = []
        
        for i in range(num_samples):
            # Create kernel
            k = generate_gaussian_kernel(self.gt_sigmas[i], self.kernel_size)
            
            # Convolve
            sig = self.gt_signals[i:i+1] # (1, 1, N)
            m = F.conv1d(sig, k, padding=self.kernel_size//2)
            
            # Add Observation Noise
            m = m + torch.randn_like(m) * noise_std
            
            self.measurements.append(m)
            
        self.measurements = torch.cat(self.measurements, dim=0)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            'measurement': self.measurements[idx],
            'gt_signal': self.gt_signals[idx],
            'gt_sigma': self.gt_sigmas[idx]
        }

# --- Main Execution Block ---

# 1. Setup Data
N = 1000
num_measurements = 10
dataset = SimulationDataset(N=N, num_samples=num_measurements, noise_std=0.001)#0.05)

# We solve for all measurements in a single batch for efficiency
# In a real large dataset, you would use a DataLoader
obs_batch = dataset.measurements # (B, 1, N)
gt_sigmas = dataset.gt_sigmas
gt_signals = dataset.gt_signals

print(f"Ground Truth Sigmas: {gt_sigmas.numpy()}")

# 2. Setup Model
model = BlindDeconvolution1D(obs_batch, kernel_size=41, signal_len=N)

# 3. Setup Optimizer
# We optimize 'latent_white_noise' and 'sigma'
optimizer = optim.Adam([
    {'params': model.latent_white_noise, 'lr': 0.1}, # Higher LR for signal usually needed
    {'params': model.sigma, 'lr': 0.01}             # LR for sigma
])

# 4. Training Loop
print("\nStarting Gradient Descent Deconvolution...")
num_steps = 20000

losses = []
sigma_history = []

for step in range(num_steps):
    optimizer.zero_grad()
    
    # Forward
    pred = model()
    
    # Loss: Data Fidelity (MSE)
    # Note: If ground truth signal energy is unconstrained, model might shrink signal
    # and grow kernel or vice versa. 
    loss = F.mse_loss(pred, obs_batch)
    
    # Backward
    loss.backward()
    optimizer.step()
    
    # --- PROJECTED GRADIENT DESCENT ---
    # Constraint: Sigma must be uniform over [1, 10]
    # We clamp the data directly
    model.sigma.data.clamp_(1.0, 10.0)
    
    losses.append(loss.item())
    sigma_history.append(model.sigma.detach().clone().numpy().flatten())
    
    if step % 200 == 0:
        print(f"Step {step}: Loss {loss.item():.6f}")
        print(f"   Sigmas Est: {model.sigma.detach().view(-1).numpy()}")

# 5. Results & Visualization
print("\nFinal Estimation:")
est_sigmas = model.sigma.detach().view(-1).numpy()
print(f"GT Sigmas:  {gt_sigmas.numpy()}")
print(f"Est Sigmas: {est_sigmas}")
print(f"Sigma Errors: {np.abs(gt_sigmas.numpy() - est_sigmas)}")

# Get estimated clean signals
est_signals = model.get_clean_signal().detach()

# Generate estimated kernels
t = torch.arange(model.kernel_size, device=model.sigma.device).float() 
t = t - (model.kernel_size - 1) / 2
t = t.view(1, -1)
sigmas = model.sigma.detach()
est_kernels = torch.exp(-t**2 / (2 * sigmas**2))
est_kernels = est_kernels / (est_kernels.sum(dim=1, keepdim=True) + 1e-8)
est_kernels = est_kernels.cpu().numpy()

# Generate ground truth kernels
gt_kernels = []
for i in range(num_measurements):
    k = generate_gaussian_kernel(gt_sigmas[i], model.kernel_size)
    gt_kernels.append(k.squeeze().numpy())
gt_kernels = np.array(gt_kernels)

# Visualization
fig, axes = plt.subplots(num_measurements, 4, figsize=(20, 3*num_measurements))
fig.suptitle("Blind Deconvolution Results (Pink Noise Prior)")

sigma_history = np.array(sigma_history)

for i in range(num_measurements):
    # Plot Signal Recovery
    ax_sig = axes[i, 0] if num_measurements > 1 else axes[0]
    ax_sig.plot(gt_signals[i, 0].numpy(), label='Ground Truth', alpha=0.7, linewidth=1)
    ax_sig.plot(est_signals[i, 0].numpy(), label='Recovered', alpha=0.7, linewidth=1, linestyle='--')
    ax_sig.set_title(f"Signal {i} (GT $\sigma$={gt_sigmas[i]:.2f})")
    ax_sig.legend()
    ax_sig.grid(True, alpha=0.3)
    
    # Plot Kernels
    ax_ker = axes[i, 1] if num_measurements > 1 else axes[1]
    kernel_coords = np.arange(model.kernel_size) - (model.kernel_size - 1) / 2
    ax_ker.plot(kernel_coords, gt_kernels[i], label='GT Kernel', alpha=0.7, linewidth=2)
    ax_ker.plot(kernel_coords, est_kernels[i], label='Estimated Kernel', alpha=0.7, linewidth=2, linestyle='--')
    ax_ker.set_title(f"Kernels (GT $\sigma$={gt_sigmas[i]:.2f}, Est $\sigma$={est_sigmas[i]:.2f})")
    ax_ker.legend()
    ax_ker.grid(True, alpha=0.3)
    
    # Plot Measurements
    ax_meas = axes[i, 2] if num_measurements > 1 else axes[2]
    ax_meas.plot(obs_batch[i, 0].numpy(), label='Measurement', alpha=0.7, linewidth=1, color='gray')
    ax_meas.set_title(f"Measurement {i} (Noisy Observation)")
    ax_meas.legend()
    ax_meas.grid(True, alpha=0.3)
    
    # Plot Sigma Convergence
    ax_sigma = axes[i, 3] if num_measurements > 1 else axes[3]
    ax_sigma.plot(sigma_history[:, i], label='Estimated Sigma')
    ax_sigma.axhline(y=gt_sigmas[i].item(), color='r', linestyle='--', label='GT Sigma')
    ax_sigma.set_ylim(0, 11)
    ax_sigma.set_title(f"Sigma Convergence (Final: {est_sigmas[i]:.2f})")
    ax_sigma.legend()
    ax_sigma.grid(True, alpha=0.3)
    
plt.tight_layout()
plt.show()
# %%
