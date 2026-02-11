import torch
import numpy as np
from typing import Dict
from .base import BaseOperator
import gc
import SimpleITK as sitk
import torch.nn.functional as F
from nitorch.core.kernels import smooth
from nitorch.spatial import affine_grid, voxel_size
from nitorch.spatial import (affine_matrix_classic, voxel_size)
from nitorch.tools._preproc_utils import _mean_space
import os

def create_input():
    """Create algorithm input dictionary."""
    return {
        'dat': None,
        'dim': None,
        'mat': None,
        'po': None,
        'file': None,
        'fname': None,
        'direc': None,
        'nam': None,
        'mat_mni': None
    }

def create_output():
    """Create algorithm output dictionary."""
    return {
        'dat': None,
        'dim': None,
        'mat': None,
    }

def create_proj_op():
    """Create projection operator dictionary."""
    return {
        'dim_x': None,
        'mat_x': None,
        'vx_x': None,
        'dim_y': None,
        'mat_y': None,
        'vx_y': None,
        'dim_yx': None,
        'mat_yx': None,
        'ratio': None,
        'smo_ker': None,
        'rigid': None,
        'scl': None,
        'dim_thick': None,
        'D_x': None,
        'D_y': None,
        'grid': None
    }

def create_settings():
    """Create algorithm settings dictionary."""
    return {
        'fname': None,
        'bound': 'zeros',
        'device': 'cuda',
        'gap': 0.0,
        'interpolation': 'linear',
        'label': None,
        'mat': None,
        'pow': (176, 176, 176), #TODO not sure if this is right. was 0
        'profile_ip': 0,
        'profile_tp': 2,
        'scaling': False,
        'vx':(1.0, 1.0, 1.0), #TODOO not sure if right was 1
        'atlas': 'mni',
        'atlas_dim': (176, 176, 176),
    }

def prepare_grid(size, device='cuda'):


    xx, yy, zz = np.meshgrid(size[0], size[1], size[2], sparse=False, indexing='ij')
    xx = torch.tensor(xx, dtype=torch.float, device=device)
    yy = torch.tensor(yy, dtype=torch.float, device=device)
    zz = torch.tensor(zz, dtype=torch.float, device=device)

    return xx, yy, zz

def deform_grid(shp_in, shp_out, A, F=None):
    """
    Create a voxel grid for grid_sample interpolation.
    
    Args:
        shp_in: tuple/list, shape of input volume (D,H,W)
        shp_out: tuple/list, shape of output grid (D_out,H_out,W_out)
        A: 4x4 affine mapping output grid -> input grid in voxel coordinates
        F: optional deformation field, shape [D_out,H_out,W_out,3]
        
    Returns:
        xx2, yy2, zz2: voxel coordinates in input space, float tensors
    """
    # Create base grid in output space
    xx, yy, zz = prepare_grid(shp_out, device=A.device)  # D_out,H_out,W_out
    if F is not None:
        xx += F[...,0]
        yy += F[...,1]
        zz += F[...,2]

    # Apply affine to get input voxel coordinates
    xx2 = A[0,0]*xx + A[0,1]*yy + A[0,2]*zz + A[0,3]
    yy2 = A[1,0]*xx + A[1,1]*yy + A[1,2]*zz + A[1,3]
    zz2 = A[2,0]*xx + A[2,1]*yy + A[2,2]*zz + A[2,3]

    # Clip to valid input voxel range
    xx2 = xx2.clamp(0, shp_in[0]-1)
    yy2 = yy2.clamp(0, shp_in[1]-1)
    zz2 = zz2.clamp(0, shp_in[2]-1)

    return xx2, yy2, zz2

def normalize_to_minus1_1(data, eps=1e-8):
    """
    Normalize data to [-1, 1] range using min-max normalization.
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
           
def voxel_to_norm(grid, shape, align_corners=True):
    """
    Convert voxel coordinates (i,j,k) into PyTorch normalized grid coordinates.

    Args:
        grid: (..., D, H, W, 3) or (..., N, 3) voxel-space coordinates
              (0 at first voxel, shape[d]-1 at last voxel).
        shape: (D, H, W) shape of the input volume
        align_corners: bool, whether to match PyTorch's grid_sample convention

    Returns:
        norm_grid: same shape as input, normalized to [-1, 1]
    """
    shape = torch.as_tensor(shape, dtype=grid.dtype, device=grid.device)
    if align_corners:
        scale = 2.0 / (shape - 1)
        norm = grid * scale - 1.0
    else:
        scale = 2.0 / shape
        norm = (grid + 0.5) * scale - 1.0

    return norm

def grid_pull_pytorch(input, grid, interpolation='linear', bound='zeros', align_corners=True, background_value=None):
    """Differentiable grid_pull in PyTorch matching NiTorch's convention.

    Args:
        input: Input tensor with shape [B, C, D, H, W], or 3D/4D tensors that will be expanded
        grid: Grid coordinates tensor with shape [B, outD, outH, outW, 3]
        interpolation: Interpolation mode ('linear' or other PyTorch modes), defaults to 'linear'
        bound: Boundary condition for padding ('zeros' or other PyTorch padding modes), defaults to 'zeros'
        align_corners: Whether to match PyTorch's grid_sample convention, defaults to True
        background_value: Optional background value to use instead of 0 for out-of-bounds regions

    Returns:
        Output tensor after grid sampling with shape [B, C, outD, outH, outW]
    """ 
    if input.ndim == 6: 
        input = input.squeeze() 

    if input.ndim == 5: 
        B, C, D, H, W = input.shape 
    elif input.ndim == 4: 
        input = input.unsqueeze(0) 
        B, C, D, H, W = input.shape 
    elif input.ndim == 3: 
        input = input.unsqueeze(0).unsqueeze(0) 
        B, C, D, H, W = input.shape 
    else: 
        raise ValueError(f"Input must be 3D, 4D, or 5D after processing, got {input.ndim}D") 
    # Convert voxel coords to normalized [-1,1] 
    grid_norm = voxel_to_norm(grid, (D, H, W), align_corners=align_corners) 
    grid_norm = grid_norm[..., [2, 1, 0]] # (D,H,W) -> (W,H,D) 
    mode = 'bilinear' if interpolation == 'linear' else interpolation
    
    if background_value is not None and background_value != 0:
        # Shift input so that desired background becomes 0
        input_shifted = input - background_value

        output = torch.nn.functional.grid_sample(
            input_shifted, grid_norm, mode=mode, padding_mode='zeros',
            align_corners=align_corners
        )

        output = output + background_value

    else:
        output = torch.nn.functional.grid_sample(
            input, grid_norm, mode=mode, padding_mode=bound,
            align_corners=align_corners
        )

    return output

def _init_y_dat(x, y, sett):
    """Make initial guesses of reconstructed image(s) using b-spline interpolation.

    Args:
        x: Algorithm input struct(s) containing observation data
        y: Algorithm output struct(s) to be initialized
        sett: Settings dictionary containing parameters

    Returns:
        y: Updated output struct(s) with initialized data using averaged resampled observations
    """
    dim_y = y[0]['dim']
    mat_y = y[0]['mat']
    for c in range(len(x)):
        dat_y = torch.zeros(dim_y, dtype=torch.float32, device=sett['device'])
        num_x = len(x[c])
        sm    = torch.zeros_like(dat_y)
        for n in range(num_x):
            # Get image data
            dat = x[c][n]['dat'][None, None, ...]
            # Make output grid
            mat = torch.linalg.solve(x[c][n]['mat'], mat_y)  # mat_x\mat_y 
            
            grid = affine_grid(mat.float(), dim_y).float()
            # Make sure the input data is also float32
            dat.to(dtype=torch.float32, device=sett['device'])
            grid = grid.to(dtype=torch.float32, device=sett['device'])

            # Do resampling
            mn = torch.min(dat)
            mx = torch.max(dat)
            with torch.amp.autocast('cuda', enabled=False):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                dat = grid_pull_pytorch(dat, grid[None, ...], bound='zeros', background_value=0)
            dat[dat < mn] = mn
            dat[dat > mx] = mx
            sm = sm + (dat[0, 0, ...] > 0) #-0.9)  # Adjust threshold for [-1,1] data
            dat_y = dat_y + dat[0, 0, ...]

        empty_mask = (sm == 0)
        sm[empty_mask] = 1.0
        dat_y[empty_mask] = 0 #-1.0  # Set empty regions to background value
        y[c]['dat'] = dat_y / sm

        # Convert to [-1, 1] to match diffusion model training
        y[c]['dat'] = 2 * y[c]['dat'] - 1
        
        # Set empty regions to -1 (background in [-1, 1] space)
        y[c]['dat'][empty_mask] = -1.0

        return y

def get_basis_functions(shape, order=3, device='cpu', dtype=torch.float32):
    """Generate polynomial basis functions for bias field modeling.
    Args:
        shape: Tuple of (D, H, W) dimensions
        order: Maximum polynomial order (default: 3)
        device: Device to place tensors on (default: 'cpu')
        dtype: Data type for tensors (default: torch.float32)
    Returns:
        List of basis function tensors, each with shape matching input shape
    """
    G = torch.meshgrid(torch.arange(shape[0]), torch.arange(shape[1]), torch.arange(shape[2]), indexing='ij')
    Gnorm = []
    for i in range(3):
        aux = G[i].type(dtype).to(device)
        Gnorm.append(2 * ((aux / (shape[i] - 1)) - 0.5))
    B = []
    for x in range(order + 1):
        for y in range(order + 1):
            for z in range(order + 1):
                if (x + y + z) <= order: 
                    b = torch.ones(shape, device=device, dtype=dtype)
                    for _ in range(x):
                        b = b * Gnorm[0]
                    for _ in range(y):
                        b = b * Gnorm[1]
                    for _ in range(z):
                        b = b * Gnorm[2]
                    B.append(b)
    return B

def get_basis_functions_dct(shape, order=3, device='cpu', dtype=torch.float32):
    """Generate DCT-based basis functions for bias field modeling.
    Args:
        shape: Tuple of (D, H, W) dimensions
        order: Maximum DCT order (default: 3)
        device: Device to place tensors on (default: 'cpu')
        dtype: Data type for tensors (default: torch.float32)
    Returns:
        List of DCT basis function tensors, each with shape matching input shape
    """
    one_d_basis_x = []
    one_d_basis_y = []
    one_d_basis_z = []
    for i in range(order):
        one_d_basis_x.append(torch.tensor(np.cos((2.0 * np.arange(shape[0]) + 1) * np.pi * (i + 1) / (2.0 * shape[0])), device=device, dtype=dtype))
        one_d_basis_y.append(torch.tensor(np.cos((2.0 * np.arange(shape[1]) + 1) * np.pi * (i + 1) / (2.0 * shape[1])), device=device, dtype=dtype))
        one_d_basis_z.append(torch.tensor(np.cos((2.0 * np.arange(shape[2]) + 1) * np.pi * (i + 1) / (2.0 * shape[2])), device=device, dtype=dtype))
    B = []
    for x in range(order + 1):
        for y in range(order + 1):
            for z in range(order + 1):
                if (x + y + z) <= order:
                    b = torch.ones(shape, device=device, dtype=dtype)
                    for _ in range(x):
                        b *= one_d_basis_x[_][:, None, None]
                    for _ in range(y):
                        b *= one_d_basis_y[_][None, :, None]
                    for _ in range(z):
                        b *= one_d_basis_z[_][None, None, :]
                    B.append(b)
    return B



class Restore(BaseOperator):
    def __init__(self, device='cuda'):
        """Initialize Restore operator.

        Args:
            device: Computing device (default: 'cuda')
        """
        self.device = device
        self.type = 'SRnoBias'

    def __call__(self, data):
        """Call forward method on data."""
        return self.forward(data)
    
    def forward(self, data):
        """Initialize Restore with data and return low-resolution measurement.

        Args:
            data: Path to data or dictionary containing 'LRpath' key

        Returns:
            Low-resolution measurement data tensor
        """

        # Init UniRes
        if isinstance(data, Dict):
            x, y, sett = init(data['LRpath'])
        else:
            x, y, sett = init(data)

        self.x = x
        self.y = y
        self.sett = sett

        self.xx_in = y[0]['dat'].shape[-3]
        self.xy_in = y[0]['dat'].shape[-2]
        self.xz_in = y[0]['dat'].shape[-1]

        return x[0][0]['dat'], y[0]['dat']

    def project(self, x):
        """Apply the forward model A(x) to the input x.

        Args:
            x: High-resolution image tensor

        Returns:
            Forward projected tensor Ax
        """
        Ax = _proj('A', x, self.x[0][0]['po'], bound=self.sett['bound'], interpolation=self.sett['interpolation'])
        return Ax

    def initialise_C(self, observation):
        """Placeholder for bias field coefficient initialization.
        """
        pass
    
    def gradient(self, x, measurement, return_loss=False, update=False, ratio=0.0, tau=1.0):
        """Compute gradient of ||A(x) - y||^2 w.r.t. x using autograd.

        Args:
            x: High-resolution image tensor to differentiate w.r.t.
            measurement: Target measurement tensor
            return_loss: Whether to return loss value along with gradient (default: False)
            update: Whether to update bias coefficients (ignored for base Restore)
            ratio: Annealing ratio (ignored for base Restore)
            tau: Noise standard deviation for data term weighting (ignore for base Restore)

        Returns:
            Gradient tensor, optionally with loss value if return_loss=True
        """

        pred_tmp = x.clone().detach().requires_grad_(True)

        with torch.amp.autocast('cuda', enabled=False):
            Ax = _proj('A', pred_tmp, self.x[0][0]['po'], bound=self.sett['bound'], interpolation='linear')
        loss = torch.nn.functional.mse_loss(Ax, measurement, reduction='sum')

        del Ax, measurement
        torch.cuda.empty_cache()
        gc.collect()
        pred_grad = torch.autograd.grad(loss, pred_tmp)[0]

        if return_loss:
            return pred_grad, loss
        else:
            return pred_grad

    def loss(self, x, measurement):
        """Compute MSE loss between A(x) and measurement.

        Args:
            x: High-resolution image tensor
            measurement: Target measurement tensor

        Returns:
            MSE loss value
        """
        Ax = _proj('A', x, self.x[0][0]['po'], bound=self.sett['bound'], interpolation='linear')

        loss = torch.nn.functional.mse_loss(Ax, measurement, reduction='sum')
        return loss


class RestoreBias(Restore):
    def __init__(self, sett=None, device='cuda', basis='polynomial', order=3, resolution=176, **kwargs):
        self.sett = sett
        self.device = device
        self.basis = basis
        self.order = order
        self.resolution = resolution
        super().__init__(device=device, **kwargs)
        self.type = 'SR'

    def _to_01(self, data):
        """Convert [-1,1] to [0,1]"""
        return (data + 1) / 2

    def _to_neg11(self, data):
        """Convert [0,1] to [-1,1]"""
        return data * 2 - 1

    def forward(self, data):
        """Initialize RestoreBias with data and return low-resolution and initial high-resolution prediction.

        Args:
            data: Path to data or dictionary containing 'LRpath' key

        Returns:
            Tuple of (low-resolution measurement tensor, high-resolution initialization tensor)
        """
        if isinstance(data, Dict):
            x, y, sett = init(data['LRpath'])
        else:
            x, y, sett = init(data)

        self.x = x
        self.y = y
       
        self.sett = sett
        
        self.xx_in = x[0][0]['dat'].shape[-3]
        self.xy_in = x[0][0]['dat'].shape[-2]
        self.xz_in = x[0][0]['dat'].shape[-1]
  
        # Get basis functions
        if self.basis=='hybrid':
            self.BFs = get_basis_functions_dct(x[0][0]['dat'].shape, self.order, self.device) + get_basis_functions(x[0][0]['dat'].shape, self.order, self.device)
        elif self.basis=='dct':
            self.BFs = get_basis_functions_dct(x[0][0]['dat'].shape, self.order, self.device)
        elif self.basis == 'polynomial':
            self.BFs = get_basis_functions(x[0][0]['dat'].shape, self.order, self.device)
        else:
            raise Exception('basis must be dct, polynomial, or hybrid')
        self.C = torch.zeros(len(self.BFs), device=self.device, dtype=torch.float32)
        self.P = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32, requires_grad=True)
        self.ratio = x[0][0]['po']['ratio']
        return x[0][0]['dat'], y[0]['dat']

    def gradient(self, x, measurement, return_loss=False, update=True, ratio=0.0, tau=1.0):
        """Compute gradient of ||A(x) - y||^2 w.r.t. x using autograd.

        Args:
            x: High-resolution image tensor to differentiate w.r.t.
            measurement: Target measurement tensor
            return_loss: Whether to return loss value along with gradient (default: False)
            update: Whether to update bias coefficients (ignored for base Restore)
            ratio: Annealing ratio (ignored for base Restore)
            tau: Noise standard deviation for data term weighting (ignore for base Restore)

        Returns:
            Gradient tensor, optionally with loss value if return_loss=True
        """
        # Forward model
        pred_tmp = x.clone().detach().requires_grad_(True)
        with torch.amp.autocast('cuda', enabled=False):
            Ax = _proj("A", pred_tmp, self.x[0][0]['po'], bound=self.sett['bound'],
                    interpolation=self.sett['interpolation']).squeeze()
        

        mask = (measurement > 0.01)

        A_basis, mask_flat = self._build_basis_matrix(mask)
        
        # Update bias coefficients
        if update:
            self._update_bias_coefficients(Ax, measurement, A_basis, mask_flat, ratio, tau=tau)
        
        # Apply bias correction and compute loss
        biasAx_corrected, _ = self._apply_bias_correction(Ax, A_basis, mask_flat)

        loss_x = torch.nn.functional.mse_loss(biasAx_corrected, measurement, reduction="sum")
        pred_grad = torch.autograd.grad(loss_x, pred_tmp, 
                                    retain_graph=False, create_graph=False)[0]

        del Ax, measurement
        torch.cuda.empty_cache()
        gc.collect()

        return (pred_grad, loss_x) if return_loss else pred_grad

        

    def initialise_C(self, measurement, bias_lr=0.01):
        """
        Initialize the bias field coefficients C using N4ITK on the measurement.

        Note: measurement is expected in [0, 1] range from the dataset.
        """
        mask = (measurement > 0.01)
        img_sitk = sitk.GetImageFromArray(measurement.cpu().numpy().astype(np.float32))
        mask_sitk = sitk.GetImageFromArray(mask.cpu().numpy().astype(np.uint8))
        n4_corrector = sitk.N4BiasFieldCorrectionImageFilter()

        _ = n4_corrector.Execute(img_sitk, mask_sitk)
        log_bias_sitk = n4_corrector.GetLogBiasFieldAsImage(img_sitk)
        log_bias = torch.tensor(sitk.GetArrayFromImage(log_bias_sitk),
                            device=measurement.device, dtype=torch.float32)
        
        mask_torch = mask.to(measurement.device)
        Itmp = log_bias[mask_torch].reshape(-1)
        A = torch.stack([bf[mask_torch] for bf in self.BFs], dim=1)
        reg_weight = 1e-3
        AtA = A.t() @ A + reg_weight * torch.eye(A.shape[1], device=A.device)
        Atb = A.t() @ Itmp

        C_init = torch.linalg.solve(AtA, Atb)

        self.C = C_init.detach().clone().requires_grad_(True)
        
        # Initialize optimizer with both parameters
        self.bias_optimizer = torch.optim.Adam([
            {'params': [self.C], 'lr': bias_lr},
            {'params': [self.P], 'lr': 0.1}
        ])

    def _build_basis_matrix(self, mask):
        """Build basis matrix for masked voxels"""
        mask_flat = mask.view(-1)
        A_basis = torch.stack([bf[mask] for bf in self.BFs], dim=1)
        return A_basis, mask_flat

    def _update_bias_coefficients(self, Ax, measurement, A_basis, mask_flat, ratio, bias_lr=0.001, poly_lr=0.1, num_steps=1, tau=1.0):
        """Update bias field coefficients using gradient descent with optimizer.

        Args:
            Ax: Forward projected image tensor
            measurement: Target measurement tensor
            A_basis: Basis matrix for masked voxels
            mask_flat: Flattened mask indicating valid voxels
            ratio: Annealing ratio for learning rate scheduling
            bias_lr: Base learning rate for bias optimizer (default: 0.0001)
            num_steps: Number of optimization steps to perform (default: 1)
            tau: Noise standard deviation for data term weighting (default: 1.0 but imported from LangevinDynamics class)

        Returns:
            None (updates self.C in place via optimizer)
        """
        if not hasattr(self, "C") or self.C is None:
            self.C = torch.zeros(len(self.BFs), device=self.device, dtype=torch.float32, requires_grad=True)

        # Initialize polynomial coefficients if not exists
        # P = [a0, a1, a2] for: output = a0 + a1*x + a2*x^2
        if not hasattr(self, "P") or self.P is None:
            # Initialize to identity-like: P = [0, 1, 0] means output = input
            self.P = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32, requires_grad=True)
    

        #if ratio < 0.6:
        #   return
        # Initialize optimizer with both parameters
        if not hasattr(self, "bias_optimizer"):
            self.bias_optimizer = torch.optim.Adam([
                {'params': [self.C], 'lr': bias_lr},
                {'params': [self.P], 'lr': poly_lr}  # ? Fixed: use poly_lr
            ])

        # Update learning rates separately
        current_bias_lr = bias_lr * ratio
        current_poly_lr = poly_lr * ratio
        is_final_steps = ratio > 0.95

        # Set learning rates for each param group separately
        self.bias_optimizer.param_groups[0]['lr'] = current_bias_lr  # ? For C
        self.bias_optimizer.param_groups[1]['lr'] = current_poly_lr  # ? For P

        # Multiple optimization steps
        for step_idx in range(num_steps):
            self.bias_optimizer.zero_grad()
            
            # Step 1: Apply polynomial contrast transform (global intensity mapping)
            Ax_poly = self.P[0] + self.P[1] * Ax.detach() + self.P[2] * (Ax.detach() ** 2)
            Ax_poly = torch.clamp(Ax_poly, 0, 1)
            
            # Step 2: Apply bias field (spatially-varying corruption) 
            log_bias = A_basis @ self.C.to(dtype=Ax.dtype, device=Ax.device)
            bias_field = torch.exp(log_bias)
            
            Ax_corrupted = Ax_poly.view(-1)[mask_flat] * bias_field
            
            # Compute loss
            error = measurement.view(-1)[mask_flat] - Ax_corrupted
            data_term = torch.sum(error**2) / (2 * tau**2)
            bias_reg = 1e-2 * torch.sum(self.C**2) / 2
            
            loss = (data_term + bias_reg) / mask_flat.sum()
            loss.backward()
            self.bias_optimizer.step()
            
            
    def _apply_bias_correction(self, Ax, A_basis, mask_flat):
        """Apply bias field correction to forward projected image.

        Args:
            Ax: Forward projected image tensor in [-1, 1] range
            A_basis: Basis matrix for masked voxels
            mask_flat: Flattened mask indicating valid voxels

        Returns:
            Tuple of (bias-corrected image in [-1, 1] range, full bias field)
        """

        log_bias = A_basis @ self.C.detach().to(dtype=Ax.dtype, device=Ax.device)
        bias_field = torch.exp(log_bias)
        
        bias_field_full = torch.ones_like(Ax.view(-1))
        bias_field_full[mask_flat] = bias_field
        bias_field_full = bias_field_full.view(Ax.shape)
        Ax_corrupted = Ax* bias_field_full

        return Ax_corrupted, bias_field_full


def _apply_scaling(dat, scl, dim_thick):
    """Apply odd/even slice scaling.

    Args:
        dat: Input tensor
        scl: Scaling factor
        dim_thick: Through-plane dimension index

    Returns:
        Scaled tensor
    """
    dat_out = torch.zeros_like(dat)
    if dim_thick == 2:
        dat_out[..., :, :, ::2] = torch.exp(scl) * dat[..., :, :, ::2]
        dat_out[..., :, :, 1::2] = torch.exp(-scl) * dat[..., :, :, 1::2]
    elif dim_thick == 1:
        dat_out[..., :, ::2, :] = torch.exp(scl) * dat[..., :, ::2, :]
        dat_out[..., :, 1::2, :] = torch.exp(-scl) * dat[..., :, 1::2, :]
    else:
        dat_out[..., ::2, :, :] = torch.exp(scl) * dat[..., ::2, :, :]
        dat_out[..., 1::2, :, :] = torch.exp(-scl) * dat[..., 1::2, :, :]
    return dat_out


def _proj_apply(operator, dat, po, bound='zeros', interpolation='linear'):
    """Apply projection operator A or At

    Args:
        operator (string): Either 'A', 'At' or 'none'.
        dat (torch.tensor): Image data.
        po: Projection operator object.
        bound (str): Boundary condition.
        interpolation (str): Interpolation mode.

    Returns:
        dat (torch.tensor): Projected image data.
    """
    if operator not in ['A', 'At', 'none']:
        raise ValueError('Undefined operator')
    if operator == 'none':
        return dat

    mat_yx = po['mat_yx']
    rigid = po['rigid']
    dim_yx = po['dim_yx']
    ratio = po['ratio']
    smo_ker = po['smo_ker']
    scl = po['scl']
    dim_thick = po['dim_thick']

    dim = dim_yx 

    mat = rigid.mm(mat_yx) #mat_yx in voxel space
    
    #convert x to 0 1 from - 1 1
    dat = (dat + 1) / 2
    dat = torch.clamp(dat, 0.0, 1.0)

    if len(ratio) == 3:  # 3D
        conv = lambda x: F.conv3d(x, smo_ker, stride=ratio, padding=0)

    else:  # 2D
        conv = lambda x: F.conv2d(x, smo_ker, stride=ratio)
    # Get grid
    grid = affine_grid(mat.type(dat.dtype), dim, jitter=False).float()[None, ...]

    if operator == 'A':
        dat = grid_pull_pytorch(dat, grid, bound=bound, background_value=0, interpolation=interpolation)
        dat = conv(dat)
        if scl != 0:
            dat = _apply_scaling(dat, scl, dim_thick)

    elif operator == 'At':
        raise NotImplementedError("Adjoint operator 'At' is not implemented yet.")

    return dat



def _proj_info(dim_y, mat_y, dim_x, mat_x, rigid=None,
              prof_ip=0, prof_tp=0, gap=0.0, device='cpu', scl=0.0,
              samp=0):
    """ Define projection operator object, to be used with _proj_apply.

    Args:
        dim_y ((int, int, int))): High-res image dimensions (3,).
        mat_y (torch.tensor): High-res affine matrix (4, 4).
        dim_x ((int, int, int))): Low-res image dimensions (3,).
        mat_x (torch.tensor): Low-res affine matrix (4, 4).
        rigid (torch.tensor): Rigid transformation aligning x to y (4, 4).
        prof_ip (int, optional): In-plane slice profile (0=rect|1=tri|2=gauss), defaults to 0.
        prof_tp (int, optional): Through-plane slice profile (0=rect|1=tri|2=gauss), defaults to 0.
        gap (float, optional): Slice-gap between 0 and 1, defaults to 0.
        device (torch.device, optional): Device. Defaults to 'cpu'.
        scl (float, optional): Odd/even slice scaling, defaults to 0.

    Returns:
        po (create_proj_op()): Projection operator object.

    """
    # Get projection operator object
    po = create_proj_op()
    # Data types
    dtype = torch.float64
    dtype_smo_ker = torch.float32
    # Output properties
    if not isinstance(dim_y, torch.Tensor):
        dim_y = torch.tensor(dim_y, device=device, dtype=dtype)
    po['dim_y'] = dim_y
    po['mat_y'] = mat_y
    po['vx_y'] = voxel_size(mat_y)
    # Input properties
    if not isinstance(dim_x, torch.Tensor):
        dim_x = torch.tensor(dim_x, device=device, dtype=dtype)
    po['dim_x'] = dim_x
    po['mat_x'] = mat_x
    po['vx_x'] = voxel_size(mat_x)

    # Number of dimensions
    ndim = len(dim_y)
    one = torch.tensor((1,) * ndim, device=device, dtype=torch.float64)
    if rigid is None:
        po['rigid'] = torch.eye(ndim + 1, device=device, dtype=dtype)
    else:
        po['rigid'] = rigid.type(dtype).to(device)
    # Slice-profile
    gap_cn = torch.zeros(ndim, device=device, dtype=dtype)
    profile = torch.tensor((prof_ip,) * ndim, device=device, dtype=dtype)
    dim_thick = torch.max(po['vx_x'], dim=0)[1]
    gap_cn[dim_thick] = gap
    profile[dim_thick] = prof_tp
    po['dim_thick'] = dim_thick


    if samp > 0:
        # Convert samp to tensor per dimension
        samp = torch.tensor((samp,) * ndim, device=device, dtype=torch.float64)

        #Intermediate to lowres
        sk_x = torch.max(one, torch.floor(samp * one / po['vx_x'] + 0.5))
        D_x = torch.diag(torch.cat((sk_x, one[0, None])))
        po.D_x = D_x
        # Modulate lowres affine and dims
        po['mat_x'] = po['mat_x'].mm(D_x)
        po['dim_x'] = D_x.inverse()[:ndim, :ndim].mm(po['dim_x'][..., None]).floor().squeeze()
        po['vx_x'] = voxel_size(po['mat_x'])

        #Intermediate to highres
        sk_y = torch.max(one, torch.floor(samp * one / po['vx_y'] + 0.5))
        if (sk_y > 1).any(): 
            D_y = torch.diag(torch.cat((sk_y, one[0, None])))
            po['D_y'] = D_y
            # Modulate HR affine and dims
            po['mat_y'] = po['mat_y'].mm(D_y)
            po['dim_y'] = D_y.inverse()[:ndim, :ndim].mm(po['dim_y'][..., None]).floor().squeeze()
            po['vx_y'] = voxel_size(po['mat_y'])
        po['vx_x'] = voxel_size(po['mat_x'])
    # Make intermediate
    ratio = torch.linalg.solve(po['mat_y'], po['mat_x'])
    ratio = (ratio[:ndim, :ndim] ** 2).sum(0).sqrt()
    ratio = ratio.ceil().clamp(1)  # ratio low/high >= 1
    ratio = ratio.clamp(min=1.0)
    
    mat_yx = torch.cat((ratio, torch.ones(1, device=device, dtype=dtype))).diag().inverse()

    po['mat_yx'] = mat_yx
    # Make elements with ratio <= 1 use dirac profile
    profile[ratio == 1] = -1
    profile = profile.int().tolist()
    # Make smoothing kernel (slice-profile)
    fwhm = (1. - gap_cn) * ratio
    smo_ker = smooth(profile, fwhm, sep=False, dtype=dtype_smo_ker, device=device)

    s = smo_ker.sum()
    if s != 0:
        smo_ker = smo_ker / s
    po['smo_ker'] = smo_ker
    po['dim_yx'] = (po['dim_x'] - 1) * ratio + 1
    
    off = torch.tensor(smo_ker.shape[-ndim:], dtype=dtype, device=device)
    off = -(off - 1) / 2
    mat_off = torch.eye(ndim + 1, dtype=torch.float64, device=device)
    mat_off[:ndim, -1] = off  
    po['dim_yx'] = po['dim_yx'] + 2 * torch.abs(off)
    po['mat_yx'] = torch.matmul(po['mat_yx'], mat_off)

    # Odd/even slice scaling
    if isinstance(scl, torch.Tensor):
        po['scl'] = scl
    else:
        po['scl'] = torch.tensor(scl, dtype=torch.float32, device=device)
    # To tuple of ints
    po['dim_y'] = tuple(po['dim_y'].int().tolist())
    po['dim_yx'] = tuple(po['dim_yx'].int().tolist())
    po['dim_x'] = tuple(po['dim_x'].int().tolist())
    po['ratio'] = tuple(ratio.int().tolist())

    return po


def _proj(operator, dat, po,  interpolation='linear', bound='zeros'):
    """
    Simple forward projection function for single observation.

    Args:
        operator (str): 'A', or 'At'.
        dat (torch.Tensor): Input image data (dim_x or dim_y).
        po: Projection operator object for this observation.
        interpolation (str): Interpolation mode.
        bound (str): Boundary mode for gradient/divergence.

    Returns:
        torch.Tensor: Projected image data.
    """

    return _proj_apply(operator, dat, po, bound=bound, interpolation=interpolation)



def init(data, sett=None):
    """Model initializer.

    Args:
        data: Path to data or list of paths
        sett: Settings object

    Returns:
        Tuple of (x, y, sett) data structures
    """
    if sett is None:
        sett = create_settings()
    with torch.no_grad():

        x = _read_data(data, sett)
        del data

        if sett['atlas'] == 'mni':
            sett['atlas_aff'] = torch.tensor(
                [[-1, 0, 0,   79],
                [ 0, 0, 1, -104],
                [ 0,-1, 0,   79],
                [ 0, 0, 0,    1]],
                dtype=torch.float64, device=sett['device']
            )
        else:
            raise ValueError('Currently only "mni" atlas is supported.')    
        y, sett = _format_y(x, sett)

        x = _proj_info_add(x, y, sett)

        y = _init_y_dat(x, y, sett)

        return x, y, sett


def _proj_info_add(x, y, sett):
    """ Adds a projection matrix encoding to each input (x).
    """
    # Build each projection operator
    for c in range(len(x)):
        dim_y = y[c]['dim']
        mat_y = y[c]['mat']
        for n in range(len(x[c])):
            A_vv    = x[c][n]['mat_mni']  # atlas_vox -> subj_vox 
            
            rigid = torch.linalg.inv(A_vv) #keep in voxel space

            # Define projection operator
            x[c][n]['po'] = _proj_info(dim_y, mat_y, x[c][n]['dim'], x[c][n]['mat'],
                                   prof_ip=sett['profile_ip'], prof_tp=sett['profile_tp'],
                                   gap=sett['gap'], device=sett['device'], rigid=rigid)
            
    return x

def _all_mat_dim_vx(x, sett):
    """ Get all images affine matrices, dimensions and voxel sizes.

    Returns:
        all_mat (torch.tensor): Image orientation matrices (N, 4, 4).
        Dim (torch.tensor): Image dimensions (N, 3).
        all_vx (torch.tensor): Image voxel sizes (N, 3).

    """
    N = sum([len(xn) for xn in x])
    all_mat = torch.zeros((N, 4, 4), device=sett['device'], dtype=torch.float64)
    all_dim = torch.zeros((N, 3), device=sett['device'], dtype=torch.float64)
    all_vx = torch.zeros((N, 3), device=sett['device'], dtype=torch.float64)

    cnt = 0
    for c in range(len(x)):
        for n in range(len(x[c])):
            all_mat[cnt, ...] = x[c][n]['mat']
            all_dim[cnt, ...] = torch.tensor(x[c][n]['dim'], 
                                         device=sett['device'], dtype=torch.float64)
            all_vx[cnt, ...] = voxel_size(x[c][n]['mat'])
            cnt += 1

    return all_mat, all_dim, all_vx


def _format_y(x, sett):
    """ Construct algorithm output struct. See _output() dataclass.

    Returns:
        y (_output()): Algorithm output struct(s).

    """
    vx_y = sett['vx']
    if vx_y == 0:
        vx_y = None
    if isinstance(vx_y, int):
        vx_y = float(vx_y)
    if isinstance(vx_y, float):
        vx_y = (vx_y,) * 3
    if vx_y is not None:
        vx_y = torch.tensor(vx_y, dtype=torch.float64, device=sett['device'])

    # Get all orientation matrices and dimensions
    all_mat, all_dim, all_vx = _all_mat_dim_vx(x, sett)
    N = all_mat.shape[0]  # Total number of observations

    # Check if all input images have the same fov/vx
    mat_same = True
    dim_same = True
    vx_same = True
    for n in range(1, N):
        mat_same = mat_same & \
            torch.equal(round(all_mat[n - 1, ...], 3), round(all_mat[n, ...], 3))
        dim_same = dim_same & \
            torch.equal(round(all_dim[n - 1, ...], 3), round(all_dim[n, ...], 3))
        vx_same = vx_same & \
            torch.equal(round(all_vx[n - 1, ...], 3), round(all_vx[n, ...], 3))


    if vx_y is None and ((N == 1) or vx_same):  
        vx_y = all_vx[0, ...]

    do_pow = (isinstance(sett['pow'], (tuple, list)) and len(sett['pow']) == 3) \
        or (isinstance(sett['pow'], int) and sett['pow'] > 0)

    # Get FOV of mean space
    mat, dim, vx_y = _mean_space(all_mat, all_dim, vx_y)


    if (sett.get('atlas_aff', None) is not None) and (sett.get('atlas_dim', None) is not None):
        
        mat = sett['atlas_aff'].to(dtype=torch.float64, device=sett['device'])
        dim = torch.as_tensor(sett['atlas_dim'], dtype=torch.float64, device=sett['device'])
        
    else:
        raise ValueError('sett[\"atlas_aff\"] and sett[\"atlas_dim\"] must be provided.')
    
    if do_pow:
        # crops output FOV to fixed dimensions
        if isinstance(sett['pow'], int):
            dim2 = ceil_pow(dim, p=2.0, l=2.0, mx=sett['pow'])
            dim3 = ceil_pow(dim, p=2.0, l=3.0, mx=sett['pow'])
            ndim = dim2
            ndim[dim3 < ndim] = dim3[dim3 < ndim]
        else:
            ndim = torch.as_tensor(sett['pow'], device=sett['device'])
        # Modulate output affine
        mat_bb = affine_matrix_classic(-((ndim - dim)/2).round())\
            .type(torch.float64).to(sett['device'])
        mat = mat.mm(mat_bb)
        dim = ndim


    dim = tuple(dim.int().tolist())
    output = create_output()
    # Assign output
    y = []
    for c in range(len(x)):
        y.append(output)
        y[c]['dim'] = dim
        y[c]['mat'] = mat.double().to(sett['device'])
    return y, sett



def _read_data(data, sett):
    """ Parse input data into algorithm input struct(s).

    Args:
        data

    Returns:
        x (_input()): Algorithm input struct(s).

    """
    
    # Sanity check
    mat_vol = sett['mat']
    if isinstance(data, str):
        file = map(data)
        dim = file.shape
        if len(dim) > 3:
            # Data is path to 4D nifti
            data = file.fdata()
            mat_vol = file.affine
    try:
        data.shape
        data = data[..., None]
        data = data[:, :, :, :, 0]
        if mat_vol is None:
            raise ValueError('Image data given as array, please also provide affine matrix in sett!')
    except AttributeError:
        pass
    if isinstance(data, str):
        data = [data]

    # Number of channels
    if mat_vol is not None:
        C = data.shape[3]
    else:
        C = len(data)

    x = []
    for c in range(C):  # Loop over channels
        x.append([])
        x[c] = []
        if mat_vol is None and isinstance(data[c], list) and (isinstance(data[c][0], str) or isinstance(data[c][0], list)):
            # Possibly multiple repeats per channel
            for n in range(len(data[c])):  # Loop over observations of channel c
                x[c].append(create_input())
                # Get data
                dat, dim, mat, fname, direc, nam, file = \
                    _read_image(data[c][n], sett['device'])
                # Assign
                x[c][n]['dat'] = dat
                x[c][n]['dim'] = dim
                x[c][n]['mat'] = mat
                x[c][n]['fname'] = fname
                x[c][n]['direc'] = direc
                x[c][n]['nam'] = nam
                x[c][n]['file'] = file
        else:
            # One repeat per channel
            input = create_input()
            n = 0
            x[c].append(input)
            # Get data
            if mat_vol is not None:
                dat, dim, mat, mat_mni, fname, direc, nam, file = \
                    _read_image([data[..., c], mat_vol], sett['device'])
            else:
                dat, dim, mat, mat_mni, fname, direc, nam, file = \
                    _read_image(data[c], sett['device'])
            # Assign
            x[c][n]['dat'] = dat
            x[c][n]['dim'] = dim
            x[c][n]['mat'] = mat
            x[c][n]['mat_mni'] = mat_mni
            x[c][n]['fname'] = fname
            x[c][n]['direc'] = direc
            x[c][n]['nam'] = nam
            x[c][n]['file'] = file

    return x




def _read_image(data, device='cpu'):
    """ Reads image data.

    Args:
        data (string|list): Path to file, or list with image data and affine matrix.
        device (string, optional): PyTorch on CPU or GPU? Defaults to 'cpu'.

    Returns:
        dat (torch.tensor()): Image data.
        dim (tuple(int)): Image dimensions.
        mat (torch.tensor(double)): Affine matrix.
        fname (string): File path
        direc (string): File directory path
        nam (string): Filename
        file 
    """
    if isinstance(data, str):
        # Load from file
        file = map(data)
        dat = file.fdata(dtype=torch.float32, device=device,
                         rand=False, cutoff=None)
        mat = file.affine.to(device).type(torch.float64)
        fname = file.filename()
        direc, nam = os.path.split(os.path.abspath(fname))
        mat_mni = None
    else:
        # Data and matrix given as list
        # Image data
        dat = data[0].squeeze()
        if not isinstance(dat, torch.Tensor):
            dat = torch.tensor(dat)
        dat = dat.float()
        dat = dat.to(device)
        dat[~torch.isfinite(dat)] = 0
        # Affine matrix
        mat = data[1].squeeze()
        if not isinstance(mat, torch.Tensor):
            mat = torch.tensor(mat)
        mat = mat.double().to(device)
        #vox to vox affine
        mat_mni = data[2].squeeze()
        if not isinstance(mat_mni, torch.Tensor):
            mat_mni = torch.tensor(mat_mni)
        mat_mni = mat_mni.double().to(device)
        file = None
        fname = None
        direc = None
        nam = None

    dat = dat.squeeze()
    dim = tuple(dat.shape)
    if len(dim) != 3:
        raise ValueError("Input image dimension required to be 3D, recieved {:}D!". \
            format(len(dim)))

    dat[~torch.isfinite(dat)] = 0.0

    return dat, dim, mat, mat_mni, fname, direc, nam, file