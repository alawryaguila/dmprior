import os
import numpy as np
from os.path import join
import torch
from torch.utils.data import Dataset
import nibabel as nib
import random
import torch.nn.functional as F
from collections import defaultdict
import pandas as pd
import logging
import matplotlib.pyplot as plt
from dmprior.utils.mni import MNI_ATLAS_AFFINE

logging.getLogger("nibabel.global").setLevel(logging.ERROR)


# =============================================================================
# Affine computation from SynthSeg segmentations
# =============================================================================

# MNI atlas parameters for affine computation
_MNI_ATLAS_AFF = np.array(MNI_ATLAS_AFFINE)
_MNI_LABELS = np.array([2,4,5,7,8,10,11,12,13,14,15,16,17,18,26,28,41,43,44,46,47,49,50,51,52,53,54,58,60,
                        1001,1002,1003,1005,1006,1007,1008,1009,1010,1011,1012,1013,1014,1015,1016,1017,1018,1019,1020,1021,1022,1023,1024,1025,1026,1027,1028,1029,1030,1031,1032,1033,1034,1035,
                        2001,2002,2003,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024,2025,2026,2027,2028,2029,2030,2031,2032,2033,2034,2035])
_MNI_ATLAS_COG = np.array([[-28.,-18.,-37.,-19.,-27.,-19.,-23.,-31.,-26.,-2.,-3.,-3.,-29.,-26.,-14.,-14.,24.,14.,31.,12.,18.,14.,19.,26.,21.,25.,22.,11.,8.,-52.,-6.,-36.,-7.,-24.,-37.,-39.,-52.,-9.,-27.,-26.,-14.,-8.,-59.,-28.,-7.,-49.,-43.,-47.,-12.,-46.,-6.,-43.,-10.,-7.,-33.,-11.,-23.,-55.,-50.,-10.,-29.,-46.,-38.,48.,4.,31.,3.,21.,33.,37.,47.,3.,24.,20.,8.,4.,54.,21.,5.,45.,38.,46.,8.,45.,3.,38.,6.,4.,29.,9.,19.,51.,49.,10.,24.,43.,33.],
                           [-30.,-17.,-13.,-36.,-40.,-22.,-3.,-5.,-9.,-14.,-31.,-21.,-15.,-1.,3.,-16.,-32.,-20.,-14.,-37.,-42.,-24.,-3.,-6.,-10.,-15.,-2.,3.,-17.,-44.,-5.,-15.,-71.,2.,-29.,-70.,-23.,-44.,-73.,22.,-57.,27.,-19.,-23.,-45.,4.,31.,20.,-68.,-38.,-33.,-26.,-60.,23.,22.,0.,-72.,-12.,-49.,49.,17.,-25.,-3.,-42.,-1.,-16.,-76.,0.,-34.,-69.,-16.,-44.,-73.,22.,-56.,28.,-18.,-25.,-45.,-3.,30.,14.,-69.,-37.,-32.,-30.,-60.,21.,21.,0.,-72.,-11.,-49.,48.,15.,-27.,-3.],
                           [12.,14.,-13.,-41.,-51.,1.,13.,3.,1.,0.,-40.,-28.,-15.,-10.,2.,-7.,11.,14.,-12.,-40.,-51.,2.,14.,4.,2.,-14.,-10.,4.,-7.,-8.,32.,40.,-14.,-21.,-28.,-4.,-28.,-3.,-35.,3.,-29.,4.,-17.,-21.,35.,18.,9.,20.,-24.,28.,25.,34.,7.,18.,35.,48.,16.,-5.,12.,22.,-18.,1.,4.,-12.,32.,43.,-11.,-21.,-29.,-3.,-27.,0.,-34.,3.,-25.,6.,-18.,-20.,36.,18.,11.,20.,-20.,26.,25.,34.,4.,24.,34.,47.,17.,-5.,10.,20.,-18.,0.,4.]])


def _getM_for_affine(ref, mov):
    """Compute affine transformation matrix from reference to moving points."""
    zmat = np.zeros(ref.shape[::-1])
    zcol = np.zeros([ref.shape[1], 1])
    ocol = np.ones([ref.shape[1], 1])
    zero = np.zeros(zmat.shape)

    A = np.concatenate([
        np.concatenate([ref.T, zero, zero, ocol, zcol, zcol], axis=1),
        np.concatenate([zero, ref.T, zero, zcol, ocol, zcol], axis=1),
        np.concatenate([zero, zero, ref.T, zcol, zcol, ocol], axis=1)
    ], axis=0)

    b = np.concatenate([mov[0, :].T, mov[1, :].T, mov[2, :].T], axis=0)
    x = np.linalg.inv(A.T @ A) @ (A.T @ b)

    M = np.stack([
        [x[0], x[1], x[2], x[9]],
        [x[3], x[4], x[5], x[10]],
        [x[6], x[7], x[8], x[11]],
        [0, 0, 0, 1]
    ])
    return M


def compute_affine_from_synthseg(synthseg_path, input_aff):
    """
    Compute MNI affine from SynthSeg segmentation.

    Args:
        synthseg_path: Path to SynthSeg segmentation file
        input_aff: Affine matrix of the input image (from nib.load().affine)

    Returns:
        numpy array: 4x4 affine transformation matrix
    """
    nlab = len(_MNI_LABELS)

    # Load synthseg segmentation
    synseg_img = nib.load(synthseg_path)
    synseg_buffer = np.squeeze(synseg_img.get_fdata())
    synseg_aff = synseg_img.affine

    # Compute center of gravity for each label
    synsegCOG = np.zeros([4, nlab])
    ok = np.ones(nlab, dtype=bool)
    for l in range(nlab):
        aux = np.where(synseg_buffer == _MNI_LABELS[l])
        if len(aux[0]) > 50:
            synsegCOG[0, l] = np.median(aux[0])
            synsegCOG[1, l] = np.median(aux[1])
            synsegCOG[2, l] = np.median(aux[2])
            synsegCOG[3, l] = 1
        else:
            ok[l] = False

    synsegCOG = (synseg_aff @ synsegCOG)[:-1, :]  # (3, nlab)

    # Compute affine transformation
    Mref = _getM_for_affine(_MNI_ATLAS_COG[:, ok], synsegCOG[:, ok])

    # Compute final affine
    affine = np.linalg.inv(input_aff) @ (Mref @ _MNI_ATLAS_AFF)
    return affine


def get_synthseg_path(image_path, synthseg_root):
    """
    Get the SynthSeg segmentation path for a given image.

    Args:
        image_path: Path to the input image
        synthseg_root: Root directory containing SynthSeg segmentations

    Returns:
        str: Path to the SynthSeg segmentation file
    """
    basename = os.path.basename(image_path)
    if basename.endswith('.nii.gz'):
        scan_name = basename[:-7]
    else:
        scan_name = basename[:-4]

    # Try different naming conventions
    candidates = [
        join(synthseg_root, f"{scan_name}_seg.nii.gz"),
        join(synthseg_root, f"{scan_name}.nii.gz"),
        join(synthseg_root, f"{scan_name}_synthseg.nii.gz"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(f"SynthSeg segmentation not found for {scan_name} in {synthseg_root}")

def show_5x3(img_hr, img_rot, img_blur, img_down, img_bias):
    """Plot a 5 x 3 panel showing each stage of the pipeline."""

    # Convert torch ? numpy
    to_np = lambda x: x.squeeze().cpu().numpy()

    hr = to_np(img_hr)
    rot = to_np(img_rot)
    blur = to_np(img_blur)
    down = to_np(img_down)
    bias = to_np(img_bias)

    stages = [
        ("High-res", hr),
        ("Rotated", rot),
        ("Gaussian Blur", blur),
        ("Downsampled", down),
        ("Bias Field", bias),
    ]

    # Choose central slices
    def midslices(vol):
        z, y, x = vol.shape
        return [
            vol[3*z//5, :, :],   # axial
            vol[:, 3*y//5, :],   # coronal
            vol[:, :, 3*x//5],   # sagittal
        ]

    fig, axes = plt.subplots(5, 3, figsize=(12, 16))

    for i, (title, vol) in enumerate(stages):
        slices = midslices(vol)
        for j in range(3):
            ax = axes[i, j]
            ax.imshow(np.rot90(slices[j]), cmap="gray")
            ax.axis("off")
            if j == 1:  # middle column
                ax.set_title(title, fontsize=13)

    plt.tight_layout()
    plt.savefig("./data_augmentation_stages.png")

def make_affine_matrix(rot, sh, s):
    """Create 3D affine transformation matrix from rotation, shear and scale parameters.

    Args:
        rot: Rotation angles for X, Y, Z axes
        sh: Shear parameters
        s: Scale factors for X, Y, Z axes

    Returns:
        3x3 affine transformation matrix
    """
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(rot[0]), -np.sin(rot[0])],
                   [0, np.sin(rot[0]), np.cos(rot[0])]])
    Ry = np.array([[np.cos(rot[1]), 0, np.sin(rot[1])],
                   [0, 1, 0],
                   [-np.sin(rot[1]), 0, np.cos(rot[1])]])
    Rz = np.array([[np.cos(rot[2]), -np.sin(rot[2]), 0],
                   [np.sin(rot[2]), np.cos(rot[2]), 0],
                   [0, 0, 1]])
    
    SHx = np.array([[1, 0, 0],
                    [sh[1], 1, 0],
                    [sh[2], 0, 1]])
    SHy = np.array([[1, sh[0], 0],
                    [0, 1, 0],
                    [0, sh[2], 1]])
    SHz = np.array([[1, 0, sh[0]],
                    [0, 1, sh[1]],
                    [0, 0, 1]])
    
    A = SHx @ SHy @ SHz @ Rx @ Ry @ Rz
    
    A[0, :] *= s[0]
    A[1, :] *= s[1]
    A[2, :] *= s[2]
    
    return A


def fast_3D_interp_torch(X, II, JJ, KK, mode='linear', default_value_linear=0.0):
    """Fast 3D interpolation for PyTorch tensors.

    Args:
        X: Input 3D or 4D tensor
        II: X-coordinate sampling points
        JJ: Y-coordinate sampling points
        KK: Z-coordinate sampling points
        mode: Interpolation mode ('linear' or 'nearest')
        default_value_linear: Default value for out-of-bounds coordinates

    Returns:
        Interpolated tensor at specified coordinates
    """
    II = II
    JJ = JJ
    KK = KK
    if II is None: 
        return X
 
    if mode=='nearest':
        IIr = torch.round(II).long()
        JJr = torch.round(JJ).long()
        KKr = torch.round(KK).long()
        IIr[IIr < 0] = 0
        JJr[JJr < 0] = 0
        KKr[KKr < 0] = 0
        IIr[IIr > (X.shape[0] - 1)] = (X.shape[0] - 1)
        JJr[JJr > (X.shape[1] - 1)] = (X.shape[1] - 1)
        KKr[KKr > (X.shape[2] - 1)] = (X.shape[2] - 1)
        if len(X.shape)==3:
            X = X[..., None] 
        Y = X[IIr, JJr, KKr]
        if Y.shape[3] == 1:
            Y = Y[:, :, :, 0]

    elif mode=='linear':
        ok = (II>0) & (JJ>0) & (KK>0) & (II<=X.shape[0]-1) & (JJ<=X.shape[1]-1) & (KK<=X.shape[2]-1)
        
        IIv = II[ok]
        JJv = JJ[ok]
        KKv = KK[ok]

        fx = torch.floor(IIv).long()
        cx = fx + 1
        cx[cx > (X.shape[0] - 1)] = (X.shape[0] - 1)
        wcx = (IIv - fx)[..., None]
        wfx = 1 - wcx

        fy = torch.floor(JJv).long()
        cy = fy + 1
        cy[cy > (X.shape[1] - 1)] = (X.shape[1] - 1)
        wcy = (JJv - fy)[..., None]
        wfy = 1 - wcy

        fz = torch.floor(KKv).long()
        cz = fz + 1
        cz[cz > (X.shape[2] - 1)] = (X.shape[2] - 1)
        wcz = (KKv - fz)[..., None]
        wfz = 1 - wcz

        if len(X.shape)==3:
            X = X[..., None] 
        
        c000 = X[fx, fy, fz]
        c100 = X[cx, fy, fz]
        c010 = X[fx, cy, fz]
        c110 = X[cx, cy, fz]
        c001 = X[fx, fy, cz]
        c101 = X[cx, fy, cz]
        c011 = X[fx, cy, cz]
        c111 = X[cx, cy, cz]

        c00 = c000 * wfx + c100 * wcx
        c01 = c001 * wfx + c101 * wcx
        c10 = c010 * wfx + c110 * wcx
        c11 = c011 * wfx + c111 * wcx

        c0 = c00 * wfy + c10 * wcy
        c1 = c01 * wfy + c11 * wcy

        c = c0 * wfz + c1 * wcz

        Y = torch.zeros([*II.shape, X.shape[3]])
        Y[ok] = c.float()
        Y[~ok] = default_value_linear   

        if Y.shape[-1]==1:
            Y = Y[...,0] 
    else:
        raise Exception('mode must be linear or nearest')
    
    return Y



def myzoom_torch(X, factor, aff=None):
    """Zoom/resize 3D tensor using trilinear interpolation.

    Args:
        X: Input 3D or 4D tensor
        factor: Scaling factors for each dimension
        aff: Optional affine matrix to update

    Returns:
        Resized tensor, and optionally updated affine matrix
    """

    if len(X.shape)==3:
        X = X[..., None]

    delta = (1.0 - factor) / (2.0 * factor)
    newsize = np.round(X.shape[:-1] * factor).astype(int)

    vx = torch.arange(delta[0], delta[0] + newsize[0] / factor[0], 1 / factor[0], dtype=torch.float, device=X.device)[:newsize[0]]
    vy = torch.arange(delta[1], delta[1] + newsize[1] / factor[1], 1 / factor[1], dtype=torch.float, device=X.device)[:newsize[1]]
    vz = torch.arange(delta[2], delta[2] + newsize[2] / factor[2], 1 / factor[2], dtype=torch.float, device=X.device)[:newsize[2]]

    vx[vx < 0] = 0
    vy[vy < 0] = 0
    vz[vz < 0] = 0
    vx[vx > (X.shape[0]-1)] = (X.shape[0]-1)
    vy[vy > (X.shape[1] - 1)] = (X.shape[1] - 1)
    vz[vz > (X.shape[2] - 1)] = (X.shape[2] - 1)

    fx = torch.floor(vx).int()
    cx = fx + 1
    cx[cx > (X.shape[0]-1)] = (X.shape[0]-1)
    wcx = (vx - fx) 
    wfx = 1 - wcx

    fy = torch.floor(vy).int()
    cy = fy + 1
    cy[cy > (X.shape[1]-1)] = (X.shape[1]-1)
    wcy = (vy - fy) 
    wfy = 1 - wcy

    fz = torch.floor(vz).int()
    cz = fz + 1
    cz[cz > (X.shape[2]-1)] = (X.shape[2]-1)
    wcz = (vz - fz) 
    wfz = 1 - wcz

    Y = torch.zeros([newsize[0], newsize[1], newsize[2], X.shape[3]], dtype=torch.float, device=X.device) 

    tmp1 = torch.zeros([newsize[0], X.shape[1], X.shape[2], X.shape[3]], dtype=torch.float, device=X.device)
    for i in range(newsize[0]):
        tmp1[i, :, :] = wfx[i] * X[fx[i], :, :] +  wcx[i] * X[cx[i], :, :]
    tmp2 = torch.zeros([newsize[0], newsize[1], X.shape[2], X.shape[3]], dtype=torch.float, device=X.device)
    for j in range(newsize[1]):
        tmp2[:, j, :] = wfy[j] * tmp1[:, fy[j], :] +  wcy[j] * tmp1[:, cy[j], :]
    for k in range(newsize[2]):
        Y[:, :, k] = wfz[k] * tmp2[:, :, fz[k]] +  wcz[k] * tmp2[:, :, cz[k]]

    if Y.shape[3] == 1:
        Y = Y[:,:,:, 0]

    if aff is not None:
        aff_new = aff.copy() 
        aff_new[:-1] = aff_new[:-1] / factor
        aff_new[:-1, -1] = aff_new[:-1, -1] - aff[:-1, :-1] @ (0.5 - 0.5 / (factor * np.ones(3)))
        return Y, aff_new
    else:
        return Y
    
def check_for_nans_and_infs(img, name):
    """
    Check for NaN or infinite values in image data and handle them appropriately.
    """
    if not np.all(np.isfinite(img)):
        os.makedirs("tmp_nan", exist_ok=True)
        np.save(f"tmp_nan/{name}_img.npy", img)
        raise ValueError(f"NaN or Inf detected in image: {name}")

    val = img.max()
    if val > 1e5 or val < -1e5:
        raise ValueError(f"[Unstable] Extremely large values in normalized image: {val}")

def lowpass_filter_gauss_3d(tensor, factors=(6, 6, 6)):
    """
    Apply a 3D Gaussian low-pass filter in Fourier space.
    """
    F = torch.fft.fftn(tensor, dim=(-3, -2, -1))
    F = torch.fft.fftshift(F, dim=(-3, -2, -1))

    shape = torch.tensor(F.shape[-3:], device=tensor.device)
    Z, Y, X = shape.tolist()

    z = torch.linspace(-1, 1, Z, device=tensor.device)
    y = torch.linspace(-1, 1, Y, device=tensor.device)
    x = torch.linspace(-1, 1, X, device=tensor.device)
    z = torch.fft.fftshift(torch.fft.fftfreq(Z, d=1.0)).to(tensor.device)
    y = torch.fft.fftshift(torch.fft.fftfreq(Y, d=1.0)).to(tensor.device)
    x = torch.fft.fftshift(torch.fft.fftfreq(X, d=1.0)).to(tensor.device)
    zz, yy, xx = torch.meshgrid(z, y, x, indexing='ij')

    sigmas = torch.tensor(factors, device=tensor.device) * 0.375
    sigmas = 1 / (2 * torch.pi * sigmas)
    sigma_z, sigma_y, sigma_x = sigmas.tolist()

    gaussian = torch.exp(
        -0.5 * (
            (zz / sigma_z) ** 2 +
            (yy / sigma_y) ** 2 +
            (xx / sigma_x) ** 2
        )
    )

    F_filtered = F * gaussian

    F_filtered_shifted = torch.fft.ifftshift(F_filtered, dim=(-3, -2, -1))
    filtered = torch.fft.ifftn(F_filtered_shifted, dim=(-3, -2, -1)).real

    return filtered, F_filtered


def simulate_thick_slice(img, factors=(1.6, 20.0, 1.6)):
    """
    Simulate thick slice acquisition by applying low-pass filtering and downsampling.
    """
    img_filtered, _ = lowpass_filter_gauss_3d(img, factors)

    new_shape = [
        int(round(s / f)) for s, f in zip(img.shape, factors)
    ]
    img_downsampled = F.interpolate(
        img_filtered[None, None], size=new_shape,
        mode='trilinear', align_corners=False
    )[0, 0]

    return img_filtered, img_downsampled

def simulate_bias_field(measurement, mask, degree=3, log_amp=0.3, device="cpu", seed=None):
    """
    Simulate a smooth multiplicative bias field for MRI images.
    """
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
    else:
        g = torch.default_generator

    shape = measurement.shape
    grids = torch.meshgrid(
        *[torch.linspace(-1, 1, s, device=device) for s in shape],
        indexing="ij"
    )
    flat = [grid.reshape(-1) for grid in grids]

    B = []
    if len(shape) == 2:
        X, Y = flat
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                B.append((X**i) * (Y**j))
    elif len(shape) == 3:
        X, Y, Z = flat
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                for k in range(degree + 1 - i - j):
                    B.append((X**i) * (Y**j) * (Z**k))
    else:
        raise ValueError("Only 2D or 3D supported")

    A = torch.stack(B, dim=1)
    nbf = A.shape[1]

    C = torch.randn(nbf, generator=g, device=device) * log_amp / (degree + 1)
    s = (A @ C).view(shape)
    s = s - s.mean()
    bias_field = torch.exp(s)
    bias_field = bias_field * mask  + 1 * (1 - mask.float())

    measurement_biased = measurement * bias_field
    return measurement_biased, bias_field
    
class Braindataset(Dataset):
    """
    Base brain dataset for medical image processing.

    """

    def __init__(
        self,
        root,
        synthseg_root,
        training,
        resolution=224,
        nonlin_scale_min=0.03,
        nonlin_scale_max=0.06,
        nonlin_std_max=4,
        max_rotation=15,
        max_shear=0.2,
        max_scaling=0.2
    ):
        """
        Initialize the brain dataset for medical image processing.

        Args:
            root: Root directory path containing brain image files
            synthseg_root: Directory path containing SynthSeg segmentations
            training: Whether this dataset is used for training (enables data augmentation)
            resolution: Target resolution for output images (default: 224)
            nonlin_scale_min: Minimum scale for nonlinear deformation (default: 0.03)
            nonlin_scale_max: Maximum scale for nonlinear deformation (default: 0.06)
            nonlin_std_max: Maximum standard deviation for nonlinear deformation (default: 4)
            max_rotation: Maximum rotation angle in degrees for augmentation (default: 15)
            max_shear: Maximum shear transformation amount for augmentation (default: 0.2)
            max_scaling: Maximum scaling factor for augmentation (default: 0.2)
        """
        super().__init__()

        # Store paths
        self.root = root
        self.synthseg_root = synthseg_root

        # Store dataset parameters
        self.resolution = resolution
        self.training = training

        # Store augmentation parameters
        self.nonlin_scale_min = nonlin_scale_min
        self.nonlin_scale_max = nonlin_scale_max
        self.nonlin_std_max = nonlin_std_max
        self.max_rotation = max_rotation
        self.max_shear = max_shear
        self.max_scaling = max_scaling

        # Initialize data and grids
        self.data_lists = self.get_filelist(self.root)
        self.prepare_grid()


    def prepare_grid(self):
        """
        Prepare coordinate grids for image processing and transformations.
        """
        self.size = self.resolution

        self.res_training_data = np.array([1.0, 1.0, 1.0])

        xx, yy, zz = np.meshgrid(range(self.size), range(self.size), range(self.size), sparse=False, indexing='ij')
        self.xx = torch.tensor(xx, dtype=torch.float)
        self.yy = torch.tensor(yy, dtype=torch.float)
        self.zz = torch.tensor(zz, dtype=torch.float)
        self.c = torch.tensor((np.array(self.size) - 1) / 2, dtype=torch.float)

        self.xc = self.xx - self.c
        self.yc = self.yy - self.c
        self.zc = self.zz - self.c 

        return
    
    def deform_grid(self, shp, A, F):
        """
        Apply affine and nonlinear transformations to coordinate grids.
        """
        if F is not None:
            xx1 = self.xx + F[:, :, :, 0]
            yy1 = self.yy + F[:, :, :, 1]
            zz1 = self.zz + F[:, :, :, 2]
        else:
            xx1 = self.xx
            yy1 = self.yy
            zz1 = self.zz
 
        xx2 = A[0, 0] * xx1 + A[0, 1] * yy1 + A[0, 2] * zz1 + A[0, 3]
        yy2 = A[1, 0] * xx1 + A[1, 1] * yy1 + A[1, 2] * zz1 + A[1, 3]
        zz2 = A[2, 0] * xx1 + A[2, 1] * yy1 + A[2, 2] * zz1 + A[2, 3]  
        xx2[xx2 < 0] = 0
        yy2[yy2 < 0] = 0
        zz2[zz2 < 0] = 0
        xx2[xx2 > (shp[0] - 1)] = shp[0] - 1
        yy2[yy2 > (shp[1] - 1)] = shp[1] - 1
        zz2[zz2 > (shp[2] - 1)] = shp[2] - 1

        x1 = torch.floor(torch.min(xx2))
        y1 = torch.floor(torch.min(yy2))
        z1 = torch.floor(torch.min(zz2))
        x2 = 1+torch.ceil(torch.max(xx2))
        y2 = 1 + torch.ceil(torch.max(yy2))
        z2 = 1 + torch.ceil(torch.max(zz2))
        xx2 -= x1
        yy2 -= y1
        zz2 -= z1

        x1 = x1.cpu().numpy().astype(int)
        y1 = y1.cpu().numpy().astype(int)
        z1 = z1.cpu().numpy().astype(int)
        x2 = x2.cpu().numpy().astype(int)
        y2 = y2.cpu().numpy().astype(int)
        z2 = z2.cpu().numpy().astype(int)

        return xx2, yy2, zz2, x1, y1, z1, x2, y2, z2

    def read_and_deform(self, file_name, dtype, deform_dict, default_value_linear_mode = None, deform_mode = 'linear', mean = 0., scale = 1., skullstrip_seg = None):
        """
        Read and apply deformation to image.
        """
        [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2] = deform_dict['grid']

        try:
            Iimg = nib.load(file_name)
        except:
            Iimg = nib.load(file_name + '.gz')
        aff = Iimg.affine

        I = torch.squeeze(torch.tensor(Iimg.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))
        I = torch.nan_to_num(I)

        # Skull-strip using SynthSeg segmentation if provided
        if skullstrip_seg is not None:
            seg_data = nib.load(skullstrip_seg).get_fdata()[x1:x2, y1:y2, z1:z2]
            brain_mask = torch.tensor((seg_data > 0).astype(float), dtype=dtype)
            I = I * brain_mask

        I -= mean
        I /= scale
        if torch.sum(I) == 0:
            pass

        if default_value_linear_mode is not None:
            if default_value_linear_mode == 'max':
                default_value_linear = torch.max(I)
            else:
                raise ValueError('Not support default_value_linear_mode:', default_value_linear_mode)
        else:
            default_value_linear = 0.


        Idef = fast_3D_interp_torch(I, xx2, yy2, zz2, deform_mode, default_value_linear)
        Idef -= torch.min(Idef)
        Idef /= torch.max(Idef)
        Idef = Idef - Idef.min()
        max_val = Idef.max()
        if max_val > 0:
            Idef = Idef / max_val
        else:
            Idef = torch.zeros_like(Idef)
        return Idef, aff

    def random_affine_transform(self, shp):
        """
        Generate random affine transformation parameters for data augmentation.
        """
        if not self.training:
            A = torch.tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float)
            scaling_factor_distances = 1.
            c2 = torch.tensor((np.array(shp[0:3]) - 1)/2, dtype=torch.float)

        else: 
            rotations = (2 * self.max_rotation * np.random.rand(3) - self.max_rotation) / 160.0 * np.pi
            shears = (2 * self.max_shear * np.random.rand(3) - self.max_shear)
            scalings = 1 + (2 * self.max_scaling * np.random.rand(3) - self.max_scaling)
            scaling_factor_distances = np.prod(scalings) ** .33333333333 
            A = torch.tensor(make_affine_matrix(rotations, shears, scalings), dtype=torch.float)
            c2 = torch.tensor((np.array(shp[0:3]) - 1)/2, dtype=torch.float)
            max_shift = (torch.tensor(np.array(shp[0:3]) - self.size, dtype=torch.float)) / 2
            max_shift[max_shift < 0] = 0
        return scaling_factor_distances, A, c2

    def random_nonlinear_transform(self):
        """
        Generate random nonlinear deformation field for data augmentation.
        """
        size_vector = np.array([self.size, self.size, self.size])
        nonlin_scale = self.nonlin_scale_min + np.random.rand(1) * (self.nonlin_scale_max - self.nonlin_scale_min)
        size_F_small = np.round(nonlin_scale * size_vector).astype(int).tolist()
        nonlin_std = self.nonlin_std_max * np.random.rand()
        Fsmall = nonlin_std * torch.randn([*size_F_small, 3], dtype=torch.float)
        F = myzoom_torch(Fsmall, size_vector / size_F_small)

        return F
    
    def __len__(self):
        """
        Get the total number of items in the dataset.
        """
        return len(self.data_lists)

    def get_filelist(self, file_path):
        """
        Recursively collect all NIfTI image files from a directory.
        """
        Filelist = []
        for home, _, files in os.walk(file_path):
            for filename in files:
                if filename.endswith('.nii'):
                    Filelist.append(os.path.join(home, filename))
        #only keep files that contain T1w in the name
        Filelist = [f for f in Filelist if 'T2w' in f]
        #Filelist = [f for f in Filelist if 'FLAIR' in f]
        return Filelist

    def _load_nib(self, filename):
        """
        Load and normalize a NIfTI image file.
        """
        return torch.tensor(nib.load(filename).get_fdata(), dtype=torch.float), nib.load(filename).affine 
    
    def normalize_to_minus1_1(self, data, eps=1e-8):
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


    def __getitem__(self, idx):
        """
        Get a single item from the brain dataset.

        Args:
            idx (int): Index of the item to retrieve

        Returns:
            dict: Dictionary containing:
                - 'target' (torch.Tensor): Normalized image tensor in range [-1, 1]
                - 'name' (str): Image filename identifier

        """
        path = self.data_lists[idx]
        img, name = self.load_image(path)
        name = name.split('.nii')[0] + '.nii'

        img = self.normalize_to_minus1_1(img.numpy())
        check_for_nans_and_infs(img, name)

        return {'target': img, 'name': name}
    
    def load_image(self, path):
        """
        Load and transform a brain image to MNI space.
        """
        nib_img = nib.load(path)
        img = nib_img.get_fdata()
        input_aff = nib_img.affine

        # Compute MNI affine from SynthSeg
        synthseg_path = get_synthseg_path(path, self.synthseg_root)
        mniaffine = compute_affine_from_synthseg(synthseg_path, input_aff)

        shp = img.shape


        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(shp, mniaffine, None)

        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}
        img, _ = self.read_and_deform(path, torch.float, deform_dict, default_value_linear_mode = None, deform_mode = 'linear', mean = 0., scale = 1.)
        img = img.unsqueeze(0)
        name = os.path.basename(path).split('.nii')[0]
        return img, name

    def normalize_to_minus1_1(self,data, eps=1e-8):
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
    
    def normalise(self, data):
        """
        Normalize data to [0, 1] range using min-max normalization.
        """
        return (data - data.min())/(data.max() - data.min()) 

    
class Brainsynthetic(Braindataset):
    """
    Synthetic brain dataset for super-resolution training.

    Creates synthetic low-resolution images from high-resolution brain scans
    by applying thick slice simulation and bias field artifacts.
    """

    def __init__(
        self,
        root,
        synthseg_root,
        training,
        resolution=224,
    ):
        """
        Initialize the synthetic brain dataset for super-resolution training.

        Args:
            root: Root directory path containing high-resolution brain image files
            synthseg_root: Directory path containing SynthSeg segmentations (includes affine matrices)
            training: Whether this dataset is used for training (enables data augmentation)
            resolution: Target resolution for output images (default: 224)
        """
        super().__init__(
            root,
            synthseg_root,
            training,
            resolution=resolution,
        )

    def __getitem__(self, idx):
        """
        Get a synthetic training pair (high-resolution target and low-resolution observation).

        Args:
            idx (int): Index of the item to retrieve

        Returns:
            dict: Dictionary containing:
                - 'target' (torch.Tensor): High-resolution image in MNI space [-1, 1]
                - 'observation' (torch.Tensor): Synthetic low-resolution image with artifacts
                - 'name' (str): Image filename identifier
                - 'aff_down' (torch.Tensor): Downsampled image affine matrix
                - 'aff_mni' (torch.Tensor): MNI space affine transformation
                - 'factors' (tuple): Downsampling factors used (1.6, 5.0, 1.6)
                - 'lr_name' (str): Low-resolution image identifier
        """
        # Load original high-resolution image and affine
        path = self.data_lists[idx]
        img = torch.tensor(nib.load(path).get_fdata(), dtype=torch.float32)
        aff = torch.tensor(nib.load(path).affine, dtype=torch.float64)

        # Compute MNI affine from SynthSeg segmentation
        synthseg_path = get_synthseg_path(path, self.synthseg_root)
        mniaffine = compute_affine_from_synthseg(synthseg_path, aff)

        # Get shape and extract filename
        shp = img.shape
        name = os.path.basename(path).split('.nii')[0]

        # Determine if using nonlinear transform (currently disabled)
        self.training = False
        F = self.random_nonlinear_transform()  if self.training else None

       
        #from scipy.ndimage import rotate as scipy_rotate
        #img_rot = torch.tensor(
        #    scipy_rotate(img.numpy(), angle=30, axes=(1, 2), reshape=False),
        #    dtype=torch.float32
        #)

        # Create synthetic low-resolution image with thick slice simulation
        downsampling_factors = (1.6, 1.6, 5.0)
        img_filtered, img_lr = simulate_thick_slice(img, factors=downsampling_factors)

        # Compute affine matrices for downsampled space
        factors_tensor = torch.tensor(downsampling_factors, device=img.device, dtype=torch.float64)
        scale_mat = torch.diag(torch.cat([factors_tensor, torch.tensor([1.0], device=img.device)]))
        aff_down = torch.tensor(aff, device=img.device, dtype=torch.float64) @ scale_mat

        # Compute MNI affine for low-resolution space
        A_vv_hr = torch.tensor(mniaffine, dtype=torch.float64, device=img.device)
        A_vv_lf = torch.linalg.inv(scale_mat) @ A_vv_hr

        # Apply deformation to get high-resolution target in MNI space
        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(shp, mniaffine, F)
        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}
        img_hr_mni, _ = self.read_and_deform(
            path, torch.float, deform_dict,
            default_value_linear_mode=None, deform_mode='linear', mean=0., scale=1.
        )
        img_hr_mni = img_hr_mni.unsqueeze(0)
        img_hr_mni = self.normalize_to_minus1_1(img_hr_mni)

        # Apply bias field corruption to low-resolution image
        mask = (img_lr > 0.01).float()
        img_lr_biased, _ = simulate_bias_field(
            img_lr.squeeze(), mask.squeeze(),
            degree=4, log_amp=3, device=img.device, seed=random.randint(0, 1e6)
        )
        img_lr_biased_norm = self.normalise(img_lr_biased)

        lr_name = f"{name}_simulated_LR"


        return {
            'target': img_hr_mni,
            'observation': img_lr_biased_norm,
            'original': img_lr_biased,
            'name': name,
            'lr_name': lr_name,
            'aff_down': aff_down,
            'aff_mni': A_vv_lf,
            'factors': downsampling_factors
        }

class BraTS(Braindataset):
    """
    Brain tumor segmentation dataset based on BraTS challenge data.

    Provides T1w brain images paired with tumor segmentation masks.
    """

    def __init__(
        self,
        root,
        synthseg_root,
        mask_root,
        training,
        resolution=224,
    ):
        """
        Initialize the BraTS (Brain Tumor Segmentation) dataset.

        Args:
            root: Root directory path containing BraTS T1w brain image files
            synthseg_root: Directory path containing SynthSeg segmentations (includes affine matrices)
            mask_root: Directory path containing tumor segmentation masks
            training: Whether this dataset is used for training (enables data augmentation)
            resolution: Target resolution for output images (default: 224)
        """
        super().__init__(
            root,
            synthseg_root,
            training,
            resolution=resolution,
        )

        # Store mask directory
        self.mask_root = mask_root

        # Load subject filtering list from BraTS metadata
        brats_data_path = '/autofs/space/almeria_001/users/aa1215/JSPS_project/BraTS_data'
        df = pd.read_excel(join(brats_data_path, 'Brats_keep.ods'), engine='odf')
        df['Subject'] = df['Subject'].astype(int)
        valid_subjects = set(df['Subject'])

        # Get mask file lists
        self.mask_lists = self.get_filelist(self.mask_root)

        # Filter data and masks to only include valid subjects
        self.data_lists = [
            x for x in self.data_lists
            if int(x.split('sub-')[-1].split('_T1w.nii.gz')[0]) in valid_subjects
        ]
        self.mask_lists = [
            x for x in self.mask_lists
            if int(x.split('sub-')[-1].split('_manual_dseg.nii.gz')[0]) in valid_subjects
        ]

        # Sort lists to ensure alignment
        self.data_lists.sort()
        self.mask_lists.sort()

    def get_filelist(self, file_path):
        """
        Get list of NIfTI files from directory.
        """
        Filelist = []
        for home, _, files in os.walk(file_path):
            for filename in files:
                if filename.endswith('.nii.gz'):
                    Filelist.append(os.path.join(home, filename))

        return Filelist
    
    def __getitem__(self, idx):
        """
        Get a BraTS tumor segmentation sample.

        Args:
            idx: Index of the item to retrieve

        Returns:
            dict: Dictionary containing:
                - 'pathology' (torch.Tensor): T1w brain image in MNI space [-1, 1]
                - 'mask' (torch.Tensor): Tumor segmentation mask
                - 'target' (torch.Tensor): Same as 'mask' for consistency
                - 'name' (str): Subject identifier
                - 'affine' (np.ndarray): Affine transformation matrix
        """
        # Load image and mask paths
        path = self.data_lists[idx]
        mask_path = self.mask_lists[idx]

        # Extract subject IDs and verify they match
        img_subj = os.path.basename(path).split('_')[0]
        mask_subj = os.path.basename(mask_path).split('_')[0]
        assert img_subj == mask_subj, (
            f"Subject mismatch: image={os.path.basename(path)}, "
            f"mask={os.path.basename(mask_path)}"
        )

        # Load image and get subject name
        subj = os.path.basename(path).split('_T1w.nii')[0]
        img = nib.load(path)
        aff = torch.tensor(img.affine, dtype=torch.float64)

        # Compute MNI affine from SynthSeg segmentation
        synthseg_path = get_synthseg_path(path, self.synthseg_root)
        mniaffine = compute_affine_from_synthseg(synthseg_path, aff)

        # Create deformation grid for MNI space transformation
        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(img.shape, mniaffine, None)
        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}

        # Apply deformation to image and mask
        img_deformed, mask_deformed, aff = self.read_and_deform(
            path, torch.float, deform_dict,
            mask=mask_path, default_value_linear_mode=None,
            deform_mode='linear', mean=0., scale=1.
        )

        # Normalize and add channel dimension
        img_deformed_norm = self.normalize_to_minus1_1(img_deformed)
        img_deformed_norm = img_deformed_norm.unsqueeze(0)
        img_deformed = img_deformed.unsqueeze(0)
        mask_deformed = mask_deformed.unsqueeze(0)

        return {
            'pathology': img_deformed_norm,
            'original_mask': img_deformed,
            'orig_path': path,
            'mask': mask_deformed,
            'target': mask_deformed,
            'name': subj,
            'affine': mniaffine
        }

    def read_and_deform(self, file_name, dtype, deform_dict, mask=None, default_value_linear_mode = None, deform_mode = 'linear', mean = 0., scale = 1.):
        """
        Read and apply deformation to image and optional mask.
        """
        [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2] = deform_dict['grid']

        try:
            Iimg = nib.load(file_name)  
        except:
            Iimg = nib.load(file_name + '.gz')

        aff = Iimg.affine

        I = torch.squeeze(torch.tensor(Iimg.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))

        I = torch.nan_to_num(I)

        I -= mean
        I /= scale
        if torch.sum(I) == 0:
            pass

        if default_value_linear_mode is not None:
            if default_value_linear_mode == 'max':
                default_value_linear = torch.max(I)
            else:
                raise ValueError('Not support default_value_linear_mode:', default_value_linear_mode)
        else:
            default_value_linear = 0.

        if mask is not None:
            try:
                Imask = nib.load(mask)

            except:
                Imask = nib.load(mask + '.gz')

            Imask = torch.squeeze(torch.tensor(Imask.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))
            Imask = torch.nan_to_num(Imask)
            Imaskdef = fast_3D_interp_torch(Imask, xx2, yy2, zz2, deform_mode, default_value_linear)
        else:
            Imaskdef = None

        Idef = fast_3D_interp_torch(I, xx2, yy2, zz2, deform_mode, default_value_linear) 
        Idef -= torch.min(Idef)
        Idef /= torch.max(Idef)

        return Idef, Imaskdef, aff

class Atlas(Braindataset):
    """
    Atlas dataset with segmentation masks.

    Filters out subjects with imaging artifacts and validates masks are non-empty.
    """

    def __init__(
        self,
        root,
        synthseg_root,
        mask_root,
        training,
        resolution=224,
    ):
        """
        Initialize Atlas dataset with segmentation masks.

        Args:
            root: Root directory path containing atlas brain image files
            synthseg_root: Directory path containing SynthSeg segmentations
            mask_root: Directory path containing segmentation masks
            training: Whether this dataset is used for training (enables data augmentation)
            resolution: Target resolution for output images (default: 224)
        """
        super().__init__(
            root,
            synthseg_root,
            training,
            resolution=resolution,
        )

        # Store mask directory
        self.mask_root = mask_root

        # Get mask file lists
        self.mask_lists = self.get_filelist(self.mask_root)

        # Sort lists to ensure alignment
        self.data_lists.sort()
        self.mask_lists.sort()

        # Define subjects with imaging artifacts to exclude
        big_artifacts = [
            '007', '012', '107', '111', '127', '128', '156', '160', '175', '190', '207', '221',
            '308', '309', '316', '317', '323', '326', '329', '351', '358', '381', '404', '405',
            '456', '465', '470', '478', '481', '487', '489', '501', '533', '550', '586', '597',
            '605', '622', '625', '628'
        ]
        med_artifacts = ['149', '165', '189', '201', '319']

        # Prefix with 'sub-' for matching
        excluded_subjects = set(['sub-' + x for x in big_artifacts + med_artifacts])

        # Helper function to extract subject ID from path
        def get_subject_id(path):
            return os.path.basename(path).split('_')[0].split('.nii')[0]

        # Filter out subjects with artifacts
        subjlist = [x for x in self.data_lists if get_subject_id(x) not in excluded_subjects]
        masklist = [x for x in self.mask_lists if get_subject_id(x) not in excluded_subjects]

        # Filter to only include subjects with non-empty masks
        valid_subjlist = []
        valid_masklist = []

        for subj_path, mask_path in zip(subjlist, masklist):
            mask_data = nib.load(mask_path).get_fdata()
            if np.any(mask_data > 0.1):
                valid_subjlist.append(subj_path)
                valid_masklist.append(mask_path)


        self.data_lists = valid_subjlist
        self.mask_lists = valid_masklist

    def get_filelist(self, file_path):
        """
        Get list of NIfTI files from directory.
        """
        Filelist = []
        for home, _, files in os.walk(file_path):
            for filename in files:
                if filename.endswith('.nii.gz'):
                    Filelist.append(os.path.join(home, filename))

        return Filelist
    
    def __getitem__(self, idx):
        """
        Load and process an atlas image with corresponding lesion mask.

        Args:
            idx: Index of the sample to retrieve

        Returns:
            dict: Dictionary containing:
                - name: Subject identifier
                - pathology: Normalized brain image with lesion [C, D, H, W]
                - mask: Lesion segmentation mask [C, D, H, W]
                - affine: Affine transformation matrix
                - target: Copy of lesion mask (same as 'mask')
        """
        # Get file paths
        img_path = self.data_lists[idx]
        mask_path = self.mask_lists[idx]

        # Verify image and mask belong to same subject
        img_subj_id = os.path.basename(img_path).split('_')[0]
        mask_subj_id = os.path.basename(mask_path).split('_')[0]
        if img_subj_id != mask_subj_id:
            raise ValueError(
                f"Image and mask subject IDs don't match. "
                f"Image: {os.path.basename(img_path)}, Mask: {os.path.basename(mask_path)}"
            )

        # Extract subject identifier
        subj_id = os.path.basename(img_path).split('.nii.gz')[0]

        # Load image
        # Load LR image in original space
        img_nii, aff = self._load_nib(img_path)

        # Compute MNI affine from SynthSeg
        synthseg_path = get_synthseg_path(img_path, self.synthseg_root)
        mni_affine = compute_affine_from_synthseg(synthseg_path, aff)

        # Compute deformation grid
        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(
            img_nii.shape,
            mni_affine,
            None
        )
        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}

        # Apply deformation to image and mask
        img_deformed, mask_deformed, aff_deformed = self.read_and_deform(
            img_path,
            torch.float,
            deform_dict,
            mask=mask_path,
            default_value_linear_mode=None,
            deform_mode='linear',
            mean=0.,
            scale=1.
        )

        # Normalize image to [-1, 1] and add channel dimension
        img_normalized = self.normalize_to_minus1_1(img_deformed)
        img_normalized = img_normalized.unsqueeze(0)  # [C, D, H, W]
        mask_deformed = mask_deformed.unsqueeze(0)  # [C, D, H, W]

        # Prepare output dictionary
        target = defaultdict()
        target['name'] = subj_id
        target['pathology'] = img_normalized
        target['original'] = img_normalized
        target['orig_path'] = img_path
        target['mask'] = mask_deformed
        target['affine'] = mni_affine
        target['target'] = mask_deformed  # Duplicate for compatibility


        return target

    def read_and_deform(self, file_name, dtype, deform_dict, mask=None, default_value_linear_mode = None, deform_mode = 'linear', mean = 0., scale = 1.):
        """
        Read and apply deformation to image and optional mask.
        """
        [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2] = deform_dict['grid']

        try:
            Iimg = nib.load(file_name)  
        except:
            Iimg = nib.load(file_name + '.gz')

        aff = Iimg.affine

        I = torch.squeeze(torch.tensor(Iimg.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))

        I = torch.nan_to_num(I)

        I -= mean
        I /= scale
        if torch.sum(I) == 0:
            pass

        if default_value_linear_mode is not None:
            if default_value_linear_mode == 'max':
                default_value_linear = torch.max(I)
            else:
                raise ValueError('Not support default_value_linear_mode:', default_value_linear_mode)
        else:
            default_value_linear = 0.

        if mask is not None:
            try:
                Imask = nib.load(mask)

            except:
                Imask = nib.load(mask + '.gz')

            Imask = torch.squeeze(torch.tensor(Imask.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))
            Imask = torch.nan_to_num(Imask)
            Imaskdef = fast_3D_interp_torch(Imask, xx2, yy2, zz2, deform_mode, default_value_linear)
        else:
            Imaskdef = None

        Idef = fast_3D_interp_torch(I, xx2, yy2, zz2, deform_mode, default_value_linear) 
        Idef -= torch.min(Idef)
        Idef /= torch.max(Idef)

        return Idef, Imaskdef, aff

class Synthsr(Braindataset):
    """
    SynthSR dataset for comparing original brain images with their synthetically enhanced versions.
    """

    def __init__(
        self,
        root,
        synthseg_root,
        synthsr_root,
        training,
        resolution=224,
    ):
        """
        Initialize the SynthSR dataset for original vs synthetic image comparison.

        Args:
            root: Root directory path containing original brain image files
            synthseg_root: Directory path containing SynthSeg segmentations (includes affine matrices)
            synthsr_root: Directory path containing SynthSR enhanced brain images
            training: Whether this dataset is used for training (enables data augmentation)
            resolution: Target resolution for output images (default: 224)
        """
        # Initialize parent Braindataset class
        super().__init__(
            root,
            synthseg_root,
            training,
            resolution=resolution,
        )

        # Store SynthSR root directory
        self.synthsr_root = synthsr_root

        # Get list of SynthSR files and sort both lists
        self.synthsr_lists = self.get_filelist(self.synthsr_root)
        self.data_lists.sort()
        self.synthsr_lists.sort()


    def extract_subject_id(self, filepath):
        """
        Extract subject ID from filepath.
        """
        fname = os.path.basename(filepath)
        fname = fname.replace(".nii.gz", "").replace(".nii", "")
        return fname.split("_")[0]



    def get_filelist(self, file_path):
        """
        Get list of NIfTI files from directory.
        """
        Filelist = []
        for home, _, files in os.walk(file_path):
            for filename in files:
                if filename.endswith('.nii.gz'):
                    Filelist.append(os.path.join(home, filename))
        return Filelist

    def __getitem__(self, idx):
        """
        Get a data item containing original and SynthSR enhanced brain images.

        Returns:
            dict: Dictionary containing:
                - original: Original brain image in MNI space [-1, 1] [C, D, H, W]
                - synthsr: SynthSR enhanced image in MNI space [-1, 1] [C, D, H, W]
                - target: Same as 'original' for consistency
                - name: Subject identifier
                - affine: Affine transformation matrix
        """
        # Get file paths
        orig_path = self.data_lists[idx]
        synthsr_path = self.synthsr_lists[idx]

        # Verify both images belong to same subject
        orig_subj_id = self.extract_subject_id(orig_path)
        synthsr_subj_id = self.extract_subject_id(synthsr_path)
        if orig_subj_id != synthsr_subj_id:
            raise ValueError(
                f"Subject mismatch: original={orig_subj_id}, SynthSR={synthsr_subj_id}"
            )

        # Load original image and affine
        orig_img_nii = nib.load(orig_path)
        aff = torch.tensor(orig_img_nii.affine, dtype=torch.float64)

        # Compute MNI affine from SynthSeg segmentation
        synthseg_path = get_synthseg_path(orig_path, self.synthseg_root)
        mni_affine = compute_affine_from_synthseg(synthseg_path, aff)

        # Load SynthSR image to get its shape
        synthsr_img_nii = nib.load(synthsr_path)

        # Compute deformation grid for original image
        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(
            orig_img_nii.shape,
            mni_affine,
            None
        )
        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}

        # Apply deformation to original image
        img_orig_deformed, aff_deformed = self.read_and_deform(
            orig_path,
            torch.float,
            deform_dict,
            default_value_linear_mode=None,
            deform_mode='linear',
            mean=0.,
            scale=1.
        )

        # Compute deformation grid for SynthSR image
        xx2, yy2, zz2, x1, y1, z1, x2, y2, z2 = self.deform_grid(
            synthsr_img_nii.shape,
            mni_affine,
            None
        )
        deform_dict = {'grid': [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2]}

        # Apply deformation to SynthSR image (skull-stripped via SynthSeg)
        img_synthsr_deformed, _ = self.read_and_deform(
            synthsr_path,
            torch.float,
            deform_dict,
            default_value_linear_mode=None,
            deform_mode='linear',
            mean=0.,
            scale=1.,
            skullstrip_seg=synthseg_path,
        )

        # Normalize both images to [-1, 1] and add channel dimension
        img_orig_normalized = self.normalize_to_minus1_1(img_orig_deformed)
        img_synthsr_normalized = self.normalize_to_minus1_1(img_synthsr_deformed)
        img_orig_normalized = img_orig_normalized.unsqueeze(0)  # [C, D, H, W]
        img_synthsr_normalized = img_synthsr_normalized.unsqueeze(0)  # [C, D, H, W]

        # Prepare output dictionary
        target = defaultdict()
        target['name'] = orig_subj_id
        target['original'] = img_orig_normalized
        target['orig_path'] = orig_path
        target['synthsr'] = img_synthsr_normalized
        target['affine'] = mni_affine
        target['target'] = img_orig_normalized  # Duplicate for consistency

        return target
    
class BrainLRHR(Dataset):
    """
    Brain low-resolution to high-resolution dataset for super-resolution tasks.
    """

    def __init__(
        self,
        LR_root,
        HR_root,
        synthseg_root,
        training,
        resolution=176
    ):
        """
        Initialize the Brain LR-HR dataset for super-resolution.

        Args:
            LR_root: Root directory path containing low-resolution brain images
            HR_root: Root directory path containing high-resolution brain images (for pairing)
            synthseg_root: Directory path containing SynthSeg segmentations
            training: Whether this dataset is used for training mode
            resolution: Target resolution for output images (default: 176)
        """
        super().__init__()

        # Store directory paths
        self.LR_root = LR_root
        self.HR_root = HR_root
        self.synthseg_root = synthseg_root

        # Store configuration
        self.resolution = resolution
        self.training = training

        # Get file lists
        self.LR_lists = self.get_filelist(self.LR_root)
        self.HR_lists = self.get_filelist(self.HR_root)

        # Initialize grid and process files to align LR/HR pairs
        self.prepare_grid()
        self.process_files()
    
    def strip_ext(self, filename):
        """
        Remove file extension from filename.
        """
        if filename.endswith('.nii.gz'):
            return filename[:-7]
        elif filename.endswith('.nii'):
            return filename[:-4]
        return filename

    def process_files(self):
        """
        Process and align LR and HR file lists based on metadata criteria.

        """
        def parse_id(path):
            parts = os.path.basename(path).split('_')
            subj = parts[0]
            mod = parts[3] 
            return subj, mod

        HR_to_drop = ['sub-00243_ses-00001_conv_T2w_sag_40959', 
                      'sub-00250_ses-00001_conv_T2w_sag_13265', 
                      'sub-00256_ses-00002_conv_T2w_sag_11480', 
                      'sub-00275_ses-00002_conv_T2w_sag_36302',
                      'sub-00292_ses-00001_conv_T2w_sag_49856',
                      'sub-00356_ses-00002_conv_T2w_sag_21094'] 
        self.HR_lists = [hr for hr in self.HR_lists if self.strip_ext(os.path.basename(hr)) not in HR_to_drop]
        HR_keys = set(parse_id(hr) for hr in self.HR_lists)
        LR_keys = set(parse_id(lr) for lr in self.LR_lists)

        lfinfo = pd.read_csv('/autofs/space/calico_004/users/dl1003/for_ana/lf_paired_scans.csv')
        common_keys = HR_keys & LR_keys
        HR_dict = defaultdict(list)
        for hr in self.HR_lists:
            HR_dict[parse_id(hr)].append(hr)

        LR_dict = defaultdict(list)
        for lr in self.LR_lists:
            LR_dict[parse_id(lr)].append(lr)

        common_keys = HR_keys & LR_keys

        random.seed(42)
        aligned_HR, aligned_LR = [], []
        for key in sorted(common_keys):
            hr_pick = random.choice(HR_dict[key])
            aligned_HR.append(hr_pick)

            lr_candidates = LR_dict[key]

            matching_rows = lfinfo[lfinfo['path_to_scan'].apply(lambda x: self.strip_ext(os.path.basename(x)) in [self.strip_ext(os.path.basename(lr)) for lr in lr_candidates])]
            if matching_rows.empty:
                continue

            if 'rc8.7.0_Beta1' in matching_rows['SoftwareVersions'].values:
                filtered = matching_rows[matching_rows['SoftwareVersions'] == 'rc8.7.0_Beta1']
            else:
                filtered = matching_rows[matching_rows['SoftwareVersions'] == 'rc8.6.0']

            min_volume = filtered['voxel_volume'].min()
            filtered = filtered[filtered['voxel_volume'] == min_volume]

            chosen_row = filtered.sample(n=1, random_state=42)
            chosen_root = self.strip_ext(os.path.basename(chosen_row['path_to_scan'].values[0]))

            lr_pick = next(lr for lr in lr_candidates if self.strip_ext(os.path.basename(lr)) == chosen_root)
            aligned_LR.append(lr_pick)

        self.HR_lists = aligned_HR
        self.LR_lists = aligned_LR

        # Count modality distribution for logging
        t1_count = sum(1 for hr in self.HR_lists if 't1' in parse_id(hr)[1].lower())
        t2_count = sum(1 for hr in self.HR_lists if 't2' in parse_id(hr)[1].lower())

        print(f"Number of subjects: {len(self.HR_lists)} (T1: {t1_count}, T2: {t2_count})")

 
    def __len__(self):
        """
        Get the length of the dataset.
        """
        return len(self.LR_lists)

    def get_filelist(self, file_path):
        """
        Get list of NIfTI files from directory.
        """
        Filelist = []
        for home, _, files in os.walk(file_path):
            for filename in files:
                if filename.endswith('.nii.gz'):
                    Filelist.append(os.path.join(home, filename))
        return Filelist

    def _load_nib(self, filename):
        """
        Load NIfTI file and normalize to [-1, 1] range.
        """
        return torch.tensor(nib.load(filename).get_fdata(), dtype=torch.float), nib.load(filename).affine   
    
    def normalise(self, data):
        """
        Normalize data to [0, 1] range using min-max normalization.
        """
        return (data - data.min())/(data.max() - data.min()) 

    def normalize_to_minus1_1(self, data, eps=1e-8):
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
        
    def __getitem__(self, idx):
        """
        Get a paired LR-HR brain image sample.

        Args:
            idx: Index of the item to retrieve

        Returns:
            dict: Dictionary containing:
                - observation: Low-resolution brain image in original space [D, H, W]
                - name: Image filename
                - aff_down: Low-resolution image affine matrix
                - aff_mni: MNI space affine transformation (computed from SynthSeg)
        """
        # Get file path
        lr_path = self.LR_lists[idx]

        # Load LR image in original space
        img_lr, aff_lr = self._load_nib(lr_path)

        mni_affine_lr = self._alignment_for_scan(lr_path, img_lr, aff_lr)

        # Extract filename
        lr_name = os.path.basename(lr_path).split('.nii')[0]
        img_lr_norm = self.normalise(img_lr)
        return {    
            'observation': img_lr_norm,
            'original': img_lr,
            'orig_path': lr_path,
            'name': lr_name,
            'aff_down': aff_lr,
            'aff_mni': mni_affine_lr,
            'affine': mni_affine_lr
        }

    def _alignment_for_scan(self, path, image, affine):
        synthseg_path = get_synthseg_path(path, self.synthseg_root)
        return compute_affine_from_synthseg(synthseg_path, affine)

    def prepare_grid(self):
        """
        Prepare coordinate grids for image processing and transformations.
        """
        self.size = self.resolution

        self.res_training_data = np.array([1.0, 1.0, 1.0])

        xx, yy, zz = np.meshgrid(range(self.size), range(self.size), range(self.size), sparse=False, indexing='ij')
        self.xx = torch.tensor(xx, dtype=torch.float)
        self.yy = torch.tensor(yy, dtype=torch.float)
        self.zz = torch.tensor(zz, dtype=torch.float)
        self.c = torch.tensor((np.array(self.size) - 1) / 2, dtype=torch.float)

        self.xc = self.xx - self.c
        self.yc = self.yy - self.c
        self.zc = self.zz - self.c 

        return
    
    def deform_grid(self, shp, A, F=None):
        """
        Create deformation grid for image transformation.
        """
        if F is not None:
            xx1 = self.xx + F[:, :, :, 0]
            yy1 = self.yy + F[:, :, :, 1]
            zz1 = self.zz + F[:, :, :, 2]
        else:
            xx1 = self.xx
            yy1 = self.yy
            zz1 = self.zz
 
        xx2 = A[0, 0] * xx1 + A[0, 1] * yy1 + A[0, 2] * zz1 + A[0, 3]
        yy2 = A[1, 0] * xx1 + A[1, 1] * yy1 + A[1, 2] * zz1 + A[1, 3]
        zz2 = A[2, 0] * xx1 + A[2, 1] * yy1 + A[2, 2] * zz1 + A[2, 3]  
        xx2[xx2 < 0] = 0
        yy2[yy2 < 0] = 0
        zz2[zz2 < 0] = 0
        xx2[xx2 > (shp[0] - 1)] = shp[0] - 1
        yy2[yy2 > (shp[1] - 1)] = shp[1] - 1
        zz2[zz2 > (shp[2] - 1)] = shp[2] - 1

        x1 = torch.floor(torch.min(xx2))
        y1 = torch.floor(torch.min(yy2))
        z1 = torch.floor(torch.min(zz2))
        x2 = 1+torch.ceil(torch.max(xx2))
        y2 = 1 + torch.ceil(torch.max(yy2))
        z2 = 1 + torch.ceil(torch.max(zz2))
        xx2 -= x1
        yy2 -= y1
        zz2 -= z1

        x1 = x1.cpu().numpy().astype(int)
        y1 = y1.cpu().numpy().astype(int)
        z1 = z1.cpu().numpy().astype(int)
        x2 = x2.cpu().numpy().astype(int)
        y2 = y2.cpu().numpy().astype(int)
        z2 = z2.cpu().numpy().astype(int)

        return xx2, yy2, zz2, x1, y1, z1, x2, y2, z2
    
    def read_and_deform(self, file_name, dtype, deform_dict, default_value_linear_mode = None, deform_mode = 'linear', mean = 0., scale = 1.):
        """
        Read and apply deformation to image.
        """
        [xx2, yy2, zz2, x1, y1, z1, x2, y2, z2] = deform_dict['grid']

        try:
            Iimg = nib.load(file_name)  
        except:
            Iimg = nib.load(file_name + '.gz')
        aff = Iimg.affine

        I = torch.squeeze(torch.tensor(Iimg.get_fdata()[x1:x2, y1:y2, z1:z2].astype(float), dtype=dtype))
        I = torch.nan_to_num(I)

        I -= mean
        I /= scale
        if torch.sum(I) == 0:
            pass

        if default_value_linear_mode is not None:
            if default_value_linear_mode == 'max':
                default_value_linear = torch.max(I)
            else:
                raise ValueError('Not support default_value_linear_mode:', default_value_linear_mode)
        else:
            default_value_linear = 0.


        Idef = fast_3D_interp_torch(I, xx2, yy2, zz2, deform_mode, default_value_linear) 
        Idef -= torch.min(Idef)
        Idef /= torch.max(Idef)
        Idef = Idef - Idef.min()
        max_val = Idef.max()
        if max_val > 0:
            Idef = Idef / max_val
        else:
            Idef = torch.zeros_like(Idef)
        return Idef, aff



class BrainClinical(BrainLRHR):
    """
    Clinical brain dataset inheriting from BrainLRHR with simplified file pairing.
    """

    def __init__(self, LR_root, HR_root, synthseg_root, training, resolution=176, *, alignment=None):
        """
        Initialize the Clinical Brain dataset for LR-HR pairs with simple alignment.

        Args:
            LR_root (str): Root directory path containing low-resolution clinical brain images
            HR_root (str): Root directory path containing high-resolution clinical brain images
            synthseg_root (str): Directory path containing SynthSeg segmentations
            training (bool): Whether this dataset is used for training mode
            resolution (int): Target resolution for output images. Default is 176.
            alignment: Optional callable (path, image, affine) returning an atlas-to-scan voxel map.

        """
        self.alignment = alignment
        super().__init__(LR_root, HR_root, synthseg_root, training, resolution=resolution)

    def get_filelist(self, file_path):
        if self.alignment is not None and os.path.isfile(file_path):
            scan = os.fspath(file_path)
            if not scan.endswith(('.nii', '.nii.gz')):
                raise ValueError(f"Expected a .nii or .nii.gz scan: {scan}")
            return [scan]
        return super().get_filelist(file_path)

    def _alignment_for_scan(self, path, image, affine):
        if self.alignment is not None:
            return self.alignment(path, image, affine)
        return super()._alignment_for_scan(path, image, affine)

    def process_files(self):
        """
        Process and pair clinical brain image files using simple index-based matching.

        """
        self.HR_lists.sort()
        self.LR_lists.sort()
        paired_list = []
        for i, hr in enumerate(self.HR_lists):
            paired_list.append((hr, self.LR_lists[i]))
        if len(paired_list) == 0:
            raise ValueError("No paired files found. Please check the LR and HR directories.")
