'''
This file implements the loss functions used in the training of the diffusion models.
'''

import torch
from utils import persistence

def check_for_nans(tensor, name):
    """Centralized NaN check function."""
    if not torch.isfinite(tensor).all():
        print(f"[DEBUG] NaN detected in {name}")
        print(f"{name}.min(): {tensor.min().item()}, max: {tensor.max().item()}")
        raise RuntimeError(f"NaN detected in {name}")

def check_for_zero_batch(tensor, name):
    """Check for zero-only images in batch."""
    if torch.any(torch.all(tensor == 0, dim=tuple(range(1, tensor.ndim)))):
        print(f"[WARN] Forward pass with zero-only image in {name}")

#----------------------------------------------------------------------------
# Loss function corresponding to the variance preserving (VP) formulation
# from the paper "Score-Based Generative Modeling through Stochastic
# Differential Equations".

@persistence.persistent_class
class VPLoss:
    def __init__(self, beta_d=19.9, beta_min=0.1, epsilon_t=1e-5):
        self.beta_d = beta_d
        self.beta_min = beta_min
        self.epsilon_t = epsilon_t

    def __call__(self, net, images, labels=None, augment_pipe=None):
        batch_size = images.shape[0]

        # Dynamically infer number of spatial dimensions
        spatial_dims = images.dim() - 2
        shape = [batch_size] + [1] * (1 + spatial_dims)

        # Sample t and sigma
        rnd_uniform = torch.rand(shape, device=images.device)
        t = self.epsilon_t + rnd_uniform * (1 - self.epsilon_t)  # Uniform [epsilon_t, 1]
        sigma = self.sigma(t)

        # Compute weight
        weight = 1 / sigma**2

        # Apply optional augmentation
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        n = torch.randn_like(y) * sigma
        noisy = y + n

        check_for_zero_batch(noisy, "batch")
        check_for_nans(noisy, "noisy image")

        # Forward model
        D_yn = net(noisy, sigma, labels, augment_labels=augment_labels)

        # Compute loss
        loss = weight * ((D_yn - y) ** 2)

        check_for_nans(loss, "VPLoss")

        return loss

    def sigma(self, t):
        t = torch.as_tensor(t, device='cuda' if torch.cuda.is_available() else 'cpu')
        return ((0.5 * self.beta_d * (t ** 2) + self.beta_min * t).exp() - 1).sqrt()

#----------------------------------------------------------------------------
# Improved loss function proposed in the paper "Elucidating the Design Space
# of Diffusion-Based Generative Models" (EDM).

@persistence.persistent_class
class EDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        print("P_mean: ", P_mean)
        print("P_std: ", P_std)
    def __call__(self, net, images, labels=None, augment_pipe=None):
        rnd_normal = torch.randn([images.shape[0], 1, 1, 1], device=images.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2
        y, augment_labels = augment_pipe(images) if augment_pipe is not None else (images, None)
        noisy = torch.randn_like(y) * sigma

        check_for_zero_batch(noisy, "batch")
        check_for_nans(noisy, "noisy image")

        D_yn = net(y + noisy, sigma, labels, augment_labels=augment_labels)
        loss = weight * ((D_yn - y) ** 2)

        check_for_nans(loss, "EDMLoss")

        return loss