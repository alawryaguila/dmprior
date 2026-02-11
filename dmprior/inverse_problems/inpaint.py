import torch
import numpy as np
from .base import BaseOperator

def normalize_to_minus1_1(data, eps=1e-8):
    """Normalize data to the range [-1, 1].

    Args:
        data: Input data (torch.Tensor, np.ndarray, or convertible to tensor)
        eps: Small epsilon value to avoid division by zero (default: 1e-8)

    Returns:
        Normalized data
    """
    if torch.is_tensor(data):
        x = data.to(dtype=torch.float32)
        mn = torch.amin(x)
        mx = torch.amax(x)
        scale = (mx - mn).clamp_min(eps)
        x = 2.0 * (x - mn) / scale - 1.0
        return x
    elif isinstance(data, np.ndarray):
        x = data.astype(np.float32, copy=False)
        mn = np.nanmin(x)
        mx = np.nanmax(x)
        scale = max(mx - mn, eps)
        x = 2.0 * (x - mn) / scale - 1.0
        return x
    else:
        x = torch.as_tensor(data, dtype=torch.float32)
        mn = torch.amin(x)
        mx = torch.amax(x)
        scale = (mx - mn).clamp_min(eps)
        return 2.0 * (x - mn) / scale - 1.0
  

class Inpaint(BaseOperator):
    def __init__(self, tau=1.0, sett=None, device='cuda', **kwargs):
        """Initialize Inpaint operator.

        Args:
            tau: Precision parameter for inpainting (default: 1.0)
            sett: Settings dictionary (default: None)
            device: Computing device (default: 'cuda')
            **kwargs: Additional keyword arguments
        """
        self.tau = tau
        self.sett = sett
        self.device = device
        self.type = 'inpaint'

    def __call__(self, data):
        """Call forward method on data."""
        return self.forward(data)

    def forward(self, data):
        """Initialize Inpaint with image and mask data.

        Args:
            data: Tuple containing (image, mask) where mask indicates missing regions

        Returns:
            Input image tensor
        """
        image, mask = data[0], data[1]

        healthy_mask = (mask == 0).float()

        healthy_indices = torch.nonzero(healthy_mask.flatten(), as_tuple=False).flatten()

        self.healthy_indices = healthy_indices
        self.total_pixels = mask.numel()

        y_obs = image.flatten()[healthy_indices]
        self.y_obs = y_obs

        return image

    def gradient(self, x, y, return_loss=False, update=False, ratio=None, tau=None):
        """Compute gradient using selection matrix approach without storing the matrix.

        Computes S^T(Sx - y_obs) using only indexing operations where S is the
        selection matrix that selects healthy (non-masked) pixels.

        Args:
            x: Current image tensor to differentiate w.r.t.
            y: Target observed image tensor
            return_loss: Whether to return loss value along with gradient (default: False)
            update: Whether to update parameters (ignored for inpainting)
            ratio: Annealing ratio (ignored for inpainting)
            tau: Precision parameter (ignored for inpainting)

        Returns:
            Gradient tensor, optionally with loss value if return_loss=True
        """
        original_shape = x.shape
        x_flat = x.flatten()

        Sx = x_flat[self.healthy_indices]

        residual = Sx - self.y_obs

        grad_flat = torch.zeros(self.total_pixels, device=x.device, dtype=x.dtype)
        grad_flat[self.healthy_indices] = residual

        grad_x = grad_flat.reshape(original_shape)

        if return_loss:
            loss = 0.5 * torch.sum(residual ** 2)
            return grad_x, loss
        else:
            return grad_x

    def mask_data(self, data):
        """Extract only the healthy (non-masked) pixels from data.

        Args:
            data: Input tensor to extract healthy pixels from

        Returns:
            Tensor containing only the healthy pixel values
        """
        data_flat = data.flatten()
        return data_flat[self.healthy_indices]
        