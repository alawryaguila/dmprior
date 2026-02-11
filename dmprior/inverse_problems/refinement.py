import torch
import numpy as np
from .base import BaseOperator

def normalize_to_minus1_1(data, eps=1e-8):
    """Normalize data to the range [-1, 1].

    Args:
        data: Input data (torch.Tensor, np.ndarray, or convertible to tensor)
        eps: Small epsilon value to avoid division by zero (default: 1e-8)

    Returns:
        Normalized data in the range [-1, 1]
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
  

class Refinement(BaseOperator):
    def __init__(self, tau=1.0, sett=None, device='cuda', **kwargs):
        """Initialize Refinement operator.

        Args:
            tau: Precision parameter for refinement (default: 1.0)
            sett: Settings dictionary (default: None)
            device: Computing device (default: 'cuda')
            **kwargs: Additional keyword arguments
        """
        self.tau = tau
        self.sett = sett
        self.device = device
        self.type = 'refinement'

    def __call__(self, data):
        """Call forward method on data."""
        return self.forward(data)

    def forward(self, data):
        """Initialize Refinement with data and return SynthSR prediction.

        Args:
            data: Input data containing SynthSR prediction

        Returns:
            SynthSR prediction tensor
        """
        _, synthsr_prediction = data[0][0], data[0][1]

        self.synthsr_prediction = synthsr_prediction.flatten()
        self.total_pixels = synthsr_prediction.numel()

        return synthsr_prediction

    def gradient(self, x, y, return_loss=False, update=False, ratio=None, tau=None):
        """Compute gradient for refinement: ||x - synthsr_prediction||².

        Args:
            x: Input tensor to differentiate w.r.t.
            y: Target SynthSR prediction tensor
            return_loss: Whether to return loss value along with gradient (default: False)
            update: Whether to update parameters (ignored for refinement)
            ratio: Annealing ratio (ignored for refinement)
            tau: Precision parameter (ignored for refinement)

        Returns:
            Gradient tensor, optionally with loss value if return_loss=True
        """
        pred_tmp = x.clone().detach().requires_grad_(True)

        residual = pred_tmp - y
        loss = 0.5 * torch.sum(residual ** 2)
        pred_grad = torch.autograd.grad(loss, pred_tmp,
                                    retain_graph=False, create_graph=False)[0]
        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

    def mask_data(self, data):
        """Return the SynthSR prediction reshaped to match data dimensions.

        Args:
            data: Reference tensor for shape information

        Returns:
            SynthSR prediction reshaped to match data shape
        """
        return self.synthsr_prediction.reshape(data.shape)