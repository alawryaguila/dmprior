import numpy as np
import torch
from ..utils import persistence
from .unets import SongUNet, DhariwalUNet
from .ddpm import UNetModel

_model_dict = {
    'DhariwalUNet': DhariwalUNet,
    'SongUNet': SongUNet, 
    'ADM': UNetModel
}


#----------------------------------------------------------------------------
# Preconditioning corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPPrecond(torch.nn.Module):
    def __init__(self,
        dim,
        img_resolution,                 # Image resolution.
        img_channels,                   # Number of color channels.
        label_dim       = 0,            # Number of class labels, 0 = unconditional.
        use_fp16        = False,        # Execute the underlying model at FP16 precision?
        beta_d          = 19.9,         # Extent of the noise level schedule.
        beta_min        = 0.1,          # Initial slope of the noise level schedule.
        M               = 1000,         # Original number of timesteps in the DDPM formulation.
        epsilon_t       = 1e-5,         # Minimum t-value used during training.
        model_type      = 'SongUNet',   # Class name of the underlying model.
        **model_kwargs,                 # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.M = M
        self.epsilon_t = epsilon_t
        self.sigma_min = float(self.sigma(epsilon_t))
        self.sigma_max = float(self.sigma(1))

        self.model = _model_dict[model_type](dim=dim, img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        # Do NOT convert x dtype here  rely on autocast outside!

        batch_size, channels = x.shape[:2]
        spatial_dims = x.dim() - 2

        # Keep sigma dtype same as x
        sigma = sigma.view(batch_size, *([1] * (spatial_dims + 1)))

        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_skip = 1
        c_out = -sigma

        c_noise = (self.M - 1) * self.sigma_inv(sigma.view(batch_size, 1))

        if self.label_dim == 0:
            class_labels = None
        else:
            if class_labels is None:
                class_labels = torch.zeros([1, self.label_dim], device=x.device, dtype=x.dtype)
            else:
                class_labels = class_labels.reshape(-1, self.label_dim).to(device=x.device, dtype=x.dtype)
        z = c_in * x
        if not torch.all(torch.isfinite(z)):
            print(f"[NaN DETECTED] sigma: {sigma.view(-1)[:5]}")
            print(f"[NaN DETECTED] c_in: min={c_in.min().item():.5f}, max={c_in.max().item():.5f}, mean={c_in.mean().item():.5f}")
            print(f"[NaN DETECTED] x: min={x.min().item():.5f}, max={x.max().item():.5f}, mean={x.mean().item():.5f}")
            print(f"[NaN DETECTED] z (c_in * x): min={z.min().item():.5f}, max={z.max().item():.5f}, mean={z.mean().item():.5f}")
            raise RuntimeError("NaN detected in c_in * x")
            

        if torch.isnan(x).any() or torch.isinf(x).any():
            print("[DEBUG] NaN or Inf in x before preconditioning")
            print("x stats:", x.min().item(), x.max().item(), x.mean().item())
            raise RuntimeError("NaN or Inf in input x")

        if torch.isnan(c_in).any() or torch.isinf(c_in).any():
            print("[DEBUG] NaN or Inf in c_in before preconditioning")
            print("c_in stats:", c_in.min().item(), c_in.max().item(), c_in.mean().item())
            raise RuntimeError("NaN or Inf in c_in")

        x_scaled = c_in * x
        if torch.isnan(x_scaled).any() or torch.isinf(x_scaled).any():
            print("[DEBUG] NaN or Inf in c_in * x before model forward")
            print("x_scaled stats:", x_scaled.min().item(), x_scaled.max().item(), x_scaled.mean().item())
            raise RuntimeError("NaN or Inf in c_in * x")

        # Forward through model  inputs are whatever dtype autocast has set
        F_x = self.model(c_in * x, c_noise.flatten(), class_labels=class_labels, **model_kwargs)

        # Output always float32 (cast after forward)
        D_x = c_skip * x + c_out * F_x #.to(torch.float32)

        return D_x

    def sigma(self, t):
        t = torch.as_tensor(t)
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

    def sigma_inv(self, sigma):
        sigma = torch.as_tensor(sigma)
        return ((self.beta_min ** 2 + 2 * self.beta_d * (1 + sigma ** 2).log()).sqrt() - self.beta_min) / self.beta_d

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------
# Preconditioning corresponding to the variance exploding (VE) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VEPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                 # Image resolution.
        img_channels,                   # Number of color channels.
        label_dim       = 0,            # Number of class labels, 0 = unconditional.
        use_fp16        = False,        # Execute the underlying model at FP16 precision?
        sigma_min       = 0.02,         # Minimum supported noise level.
        sigma_max       = 100,          # Maximum supported noise level.
        model_type      = 'SongUNet',   # Class name of the underlying model.
        **model_kwargs,                 # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.model = _model_dict[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = 1
        c_out = sigma
        c_in = 1
        c_noise = (0.5 * sigma).log()

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------
# Preconditioning corresponding to improved DDPM (iDDPM) formulation from
# the paper "Improved Denoising Diffusion Probabilistic Models".

@persistence.persistent_class
class iDDPMPrecond(torch.nn.Module):
    def __init__(self,
        img_resolution,                     # Image resolution.
        img_channels,                       # Number of color channels.
        label_dim       = 0,                # Number of class labels, 0 = unconditional.
        use_fp16        = False,            # Execute the underlying model at FP16 precision?
        C_1             = 0.001,            # Timestep adjustment at low noise levels.
        C_2             = 0.008,            # Timestep adjustment at high noise levels.
        M               = 1000,             # Original number of timesteps in the DDPM formulation.
        model_type      = 'DhariwalUNet',   # Class name of the underlying model.
        **model_kwargs,                     # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.C_1 = C_1
        self.C_2 = C_2
        self.M = M
        self.model = _model_dict[model_type](img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels*2, label_dim=label_dim, **model_kwargs)

        u = torch.zeros(M + 1)
        for j in range(M, 0, -1): # M, ..., 1
            u[j - 1] = ((u[j] ** 2 + 1) / (self.alpha_bar(j - 1) / self.alpha_bar(j)).clip(min=C_1) - 1).sqrt()
        self.register_buffer('u', u)
        self.sigma_min = float(u[M - 1])
        self.sigma_max = float(u[0])

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = 1
        c_out = -sigma
        c_in = 1 / (sigma ** 2 + 1).sqrt()
        c_noise = self.M - 1 - self.round_sigma(sigma, return_index=True).to(torch.float32)

        F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x[:, :self.img_channels].to(torch.float32)
        return D_x

    def alpha_bar(self, j):
        j = torch.as_tensor(j)
        return (0.5 * np.pi * j / self.M / (self.C_2 + 1)).sin() ** 2

    def round_sigma(self, sigma, return_index=False):
        sigma = torch.as_tensor(sigma)
        index = torch.cdist(sigma.to(self.u.device).to(torch.float32).reshape(1, -1, 1), self.u.reshape(1, -1, 1)).argmin(2)
        result = index if return_index else self.u[index.flatten()].to(sigma.dtype)
        return result.reshape(sigma.shape).to(sigma.device)

#----------------------------------------------------------------------------
# Improved preconditioning proposed in the paper "Elucidating the Design
# Space of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMPrecond(torch.nn.Module):
    def __init__(self,
        dim,
        img_resolution,                     # Image resolution.
        img_channels,                       # Number of color channels.
        label_dim       = 0,                # Number of class labels, 0 = unconditional.
        use_fp16        = False,            # Execute the underlying model at FP16 precision?
        sigma_min       = 0,                # Minimum supported noise level.
        sigma_max       = float('inf'),     # Maximum supported noise level.
        sigma_data      = 0.5,              # Expected standard deviation of the training data.
        model_type      = 'DhariwalUNet',   # Class name of the underlying model.
        **model_kwargs,                     # Keyword arguments for the underlying model.
    ):
        super().__init__()
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.label_dim = label_dim
        self.use_fp16 = use_fp16
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.model = _model_dict[model_type](dim=dim, img_resolution=img_resolution, in_channels=img_channels, out_channels=img_channels, label_dim=label_dim, **model_kwargs)

    def forward(self, x, sigma, class_labels=None, force_fp32=False, **model_kwargs):
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        class_labels = None if self.label_dim == 0 else torch.zeros([1, self.label_dim], device=x.device) if class_labels is None else class_labels.to(torch.float32).reshape(-1, self.label_dim)
        dtype = torch.float16 if (self.use_fp16 and not force_fp32 and x.device.type == 'cuda') else torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4
        z = c_in * x
        if not torch.all(torch.isfinite(z)):
            print(f"[NaN DETECTED] sigma: {sigma.view(-1)[:5]}")
            print(f"[NaN DETECTED] c_in: min={c_in.min().item():.5f}, max={c_in.max().item():.5f}, mean={c_in.mean().item():.5f}")
            print(f"[NaN DETECTED] x: min={x.min().item():.5f}, max={x.max().item():.5f}, mean={x.mean().item():.5f}")
            print(f"[NaN DETECTED] z (c_in * x): min={z.min().item():.5f}, max={z.max().item():.5f}, mean={z.mean().item():.5f}")
            raise RuntimeError("NaN detected in c_in * x")
            

        if torch.isnan(x).any() or torch.isinf(x).any():
            print("[DEBUG] NaN or Inf in x before preconditioning")
            print("x stats:", x.min().item(), x.max().item(), x.mean().item())
            raise RuntimeError("NaN or Inf in input x")

        if torch.isnan(c_in).any() or torch.isinf(c_in).any():
            print("[DEBUG] NaN or Inf in c_in before preconditioning")
            print("c_in stats:", c_in.min().item(), c_in.max().item(), c_in.mean().item())
            raise RuntimeError("NaN or Inf in c_in")
        
        #F_x = self.model((c_in * x).to(dtype), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        F_x = self.model((c_in * x), c_noise.flatten(), class_labels=class_labels, **model_kwargs)
        #assert F_x.dtype == dtype
        D_x = c_skip * x + c_out * F_x #.to(torch.float32)
        return D_x

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)

#----------------------------------------------------------------------------


_precond_dict = {
    'vp': VPPrecond,
    've': VEPrecond,
    'iddpm': iDDPMPrecond,
    'edm': EDMPrecond
}


def get_model(name, **kwargs):
    return _precond_dict[name.lower()](**kwargs)
