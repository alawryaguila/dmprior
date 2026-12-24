"""
Inference module for dmprior CLI.
Runs DAPS algorithm for super-resolution, inpainting, and refinement tasks.
"""
import os
import gc
import warnings
import logging
import subprocess
import shutil
from itertools import islice
from nitorch.spatial import affine_grid
import nibabel as nib
import numpy as np
from dmprior.inverse_problems.restore import grid_pull_pytorch  
# Suppress nitorch backend warning
logging.getLogger("nitorch").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)

warnings.filterwarnings("ignore", category=FutureWarning, module=r".*nitorch.*")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def check_synthseg_available():
    """Check if mri_synthseg is available in PATH."""
    return shutil.which("mri_synthseg") is not None


def check_synthsr_available():
    """Check if mri_synthsr is available in PATH."""
    return shutil.which("mri_synthsr") is not None


def ensure_synthsr_available(input_dir, synthsr_path):
    """
    Ensure SynthSR outputs exist for all NIfTI files in a directory.
    Runs mri_synthsr on files that don't have outputs.

    Args:
        input_dir: Directory containing input NIfTI files
        synthsr_path: Directory to save/find SynthSR outputs
    """
    os.makedirs(synthsr_path, exist_ok=True)

    # Collect all NIfTI files
    nii_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.endswith(".nii.gz") or f.endswith(".nii"):
                nii_files.append(os.path.join(root, f))
    nii_files.sort()

    print(f"Checking SynthSR for {len(nii_files)} files...")

    for file_path in nii_files:
        # Get scan name
        basename = os.path.basename(file_path)
        if basename.endswith(".nii.gz"):
            scan_name = basename[:-7]
        else:
            scan_name = basename[:-4]

        # Check if SynthSR output exists
        synthsr_file = os.path.join(synthsr_path, f"{scan_name}_synthsr.nii.gz")
        synthsr_file_alt = os.path.join(synthsr_path, f"{scan_name}.nii.gz")
        synthsr_file_alt2 = os.path.join(synthsr_path, basename)

        if os.path.exists(synthsr_file) or os.path.exists(synthsr_file_alt) or os.path.exists(synthsr_file_alt2):
            print(f"  SynthSR exists: {scan_name}")
            continue

        # Run SynthSR
        if not check_synthsr_available():
            raise RuntimeError("mri_synthsr not found and no pre-computed SynthSR output. Please source FreeSurfer.")

        print(f"  Running SynthSR on: {scan_name}")
        cmd = ["mri_synthsr", "--i", file_path, "--o", synthsr_file, "--threads", "8"]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            print(f"    Saved: {synthsr_file}")
        except subprocess.CalledProcessError as e:
            print(f"    ERROR running SynthSR: {e}")


def ensure_synthseg_available(input_dir, synthseg_path):
    """
    Ensure SynthSeg segmentations exist for all NIfTI files in a directory.
    Runs mri_synthseg on files that don't have segmentations.

    Args:
        input_dir: Directory containing input NIfTI files
        synthseg_path: Directory to save/find SynthSeg segmentations
    """
    os.makedirs(synthseg_path, exist_ok=True)

    # Collect all NIfTI files
    nii_files = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if f.endswith(".nii.gz") or f.endswith(".nii"):
                nii_files.append(os.path.join(root, f))
    nii_files.sort()

    print(f"Checking SynthSeg for {len(nii_files)} files...")

    for file_path in nii_files:
        # Get scan name
        basename = os.path.basename(file_path)
        if basename.endswith(".nii.gz"):
            scan_name = basename[:-7]
        else:
            scan_name = basename[:-4]

        # Check if SynthSeg segmentation exists
        synthseg_file = os.path.join(synthseg_path, f"{scan_name}_seg.nii.gz")
        synthseg_file_alt = os.path.join(synthseg_path, f"{scan_name}.nii.gz")
        synthseg_file_alt2 = os.path.join(synthseg_path, f"{scan_name}_synthseg.nii.gz")

        if os.path.exists(synthseg_file) or os.path.exists(synthseg_file_alt) or os.path.exists(synthseg_file_alt2):
            print(f"  SynthSeg exists: {scan_name}")
            continue

        # Run SynthSeg
        if not check_synthseg_available():
            raise RuntimeError("mri_synthseg not found and no pre-computed segmentation. Please source FreeSurfer.")

        print(f"  Running SynthSeg on: {scan_name}")
        cmd = ["mri_synthseg", "--i", file_path, "--o", synthseg_file, "--threads", "8", "--fast"]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            print(f"    Saved: {synthseg_file}")
        except subprocess.CalledProcessError as e:
            print(f"    ERROR running SynthSeg: {e}")


def load_model(prior_path, device, resolution=176, use_fp16=True):
    """Load pretrained EDM model with hardcoded architecture."""
    from dmprior.models.precond import EDMPrecond

    net = EDMPrecond(
        model_type="DhariwalUNet",
        dim=3,
        use_fp16=use_fp16,
        img_resolution=resolution,
        img_channels=1,
        label_dim=0,
        model_channels=128,
        channel_mult=[1, 2, 2],
        attn_resolutions=[16],
        num_blocks=1,
        dropout=0.0,
    )

    ckpt = torch.load(prior_path, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["ema"])
    net = net.to(device)
    net.eval()

    for p in net.parameters():
        p.requires_grad_(False)

    del ckpt
    gc.collect()
    torch.cuda.empty_cache()

    return net


def create_daps_algorithm(forward_op, net, task="sr"):
    """Create DAPS algorithm with hardcoded parameters based on task."""
    from .training.daps_algorithm import DAPS


    if task == "sr":
        lgvd_tau = 0.005
    elif task == "inpaint":
        lgvd_tau = 0.005
    else:  # refine
        lgvd_tau = 0.05

    algo = DAPS(
        forward_op=forward_op,
        net=net,
        annealing_scheduler_config={
            "num_steps": 50,
            "sigma_max": 100,
            "sigma_min": 0.1,
            "sigma_final": 0,
            "schedule": "linear",
            "timestep": "poly-7",
        },
        diffusion_scheduler_config={
            "num_steps": 5,
            "sigma_min": 0.01,
            "sigma_final": 0,
            "schedule": "linear",
            "timestep": "poly-7",
        },
        lgvd_config={
            "num_steps": 20,
            "lr": 1e-4,
            "tau": lgvd_tau,
            "lr_min_ratio": 0.01,
        },
    )
    return algo


def run_sr(input_path, output_path, prior_path, synthseg_path=None, device="cuda", num_samples=None, *,
           affine_path=None, register=False, already_mni=False):
    """
    Run super-resolution with bias field correction.

    Args:
        input_path: Path to an LR NIfTI or directory (SynthSeg requires a directory)
        output_path: Path to save reconstructions
        prior_path: Path to pretrained model checkpoint
        synthseg_path: Path to SynthSeg segmentations directory (runs SynthSeg if files missing)
        device: Computing device
        num_samples: Limit number of samples to process (None = all)
        affine_path: Single .npy file or directory of atlas-to-scan voxel maps
        register: Estimate alignment from the scan and bundled MNI305 atlas intensities
        already_mni: Use the scan header's MNI world coordinates
    """
    from .training.dataset import BrainClinical
    from .inverse_problems.restore import RestoreBias
    from .utils.alignment import IntensityRegistration, already_mni_affine, load_scan_affines, select_mode

    mode = select_mode(synthseg_path, affine_path, register, already_mni)
    alignment = None
    if mode == "synthseg":
        if not os.path.isdir(input_path):
            raise ValueError("--synthseg requires a directory of .nii.gz inputs.")
        print("Ensuring SynthSeg segmentations are available...")
        ensure_synthseg_available(input_path, synthseg_path)
    else:
        if mode == "register":
            registration = IntensityRegistration.from_mni305()

        def alignment(path, image, affine):
            if image.ndim != 3:
                raise ValueError(f"{path}: SR requires a 3D NIfTI scan.")
            if mode == "affine":
                return matrices[path]
            if mode == "already-mni":
                return already_mni_affine(affine)
            print(f"Registering {path} to the bundled MNI305 atlas...")
            try:
                return registration(image.numpy(), affine)
            except (RuntimeError, ValueError) as error:
                raise ValueError(f"Intensity registration failed for {path}: {error}") from error

    print("Loading dataset...")
    dataset = BrainClinical(
        LR_root=input_path,
        HR_root=input_path,
        synthseg_root=synthseg_path,
        training=False,
        resolution=176,
        alignment=alignment,
    )
    if mode == "affine":
        matrices = load_scan_affines(input_path, dataset.LR_lists, affine_path)

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_path, exist_ok=True)
    torch.manual_seed(0)

    print(f"Using device: {device}")
    print("Loading model...")
    net = load_model(prior_path, device, resolution=176, use_fp16=True)

    print("Setting up forward operator...")
    forward_op = RestoreBias(device=device)

    print("Creating DAPS algorithm...")
    algo = create_daps_algorithm(forward_op, net, task="sr")

    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    total = len(dataset) if num_samples is None else max(0, min(num_samples, len(dataset)))
    print(f"Processing {total} images...")
    for i, data in enumerate(islice(dataloader, total)):
        if isinstance(data, dict):
            for key, val in data.items():
                if isinstance(val, torch.Tensor):
                    data[key] = val.to(device)

            name = data.get("name", [f"sample_{i}"])
            name = name[0] if isinstance(name, list) else name

            print(f"\n[{i+1}/{total}] Processing: {name}")

            observation, init_y = forward_op([[data["observation"], data["aff_down"], data["aff_mni"]]])
            observation = observation.detach()
            init_y = init_y.detach()

            # Run inference
            print("  Running DAPS inference...")
            recon = algo.inference(observation, init_y=init_y, num_samples=1)

            save_reconstruction(recon, name, output_path, data["orig_path"], data["affine"], task="sr")

            # Cleanup
            del observation, init_y, recon
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nDone! Results saved to {output_path}")


def run_inpaint(input_path, mask_path, output_path, prior_path, synthseg_path, device="cuda", num_samples=None):
    """
    Run inpainting with lesion masks.

    Uses Atlas dataset and Inpaint forward operator.

    Args:
        input_path: Path to input images
        mask_path: Path to lesion masks
        output_path: Path to save reconstructions
        prior_path: Path to pretrained model checkpoint
        synthseg_path: Path to SynthSeg segmentations directory (runs SynthSeg if files missing)
        device: Computing device
        num_samples: Limit number of samples to process (None = all)
    """
    from .training.dataset import Atlas
    from .inverse_problems.inpaint import Inpaint

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_path, exist_ok=True)
    torch.manual_seed(0)

    # Ensure synthseg segmentations are available (runs SynthSeg if missing)
    os.makedirs(synthseg_path, exist_ok=True)
    print("Ensuring SynthSeg segmentations are available...")
    ensure_synthseg_available(input_path, synthseg_path)

    print(f"Using device: {device}")
    print("Loading model...")
    net = load_model(prior_path, device, resolution=176, use_fp16=True)

    print("Setting up forward operator...")
    forward_op = Inpaint(tau=0.1, device=device)

    print("Creating DAPS algorithm...")
    algo = create_daps_algorithm(forward_op, net, task="inpaint")

    print("Loading dataset...")
    dataset = Atlas(
        root=input_path,
        mask_root=mask_path,
        synthseg_root=synthseg_path,
        resolution=176,
        training=False,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    print(f"Processing {total} images...")
    for i, data in enumerate(dataloader):
        if num_samples is not None and i >= num_samples:
            break
        if isinstance(data, dict):
            for key, val in data.items():
                if isinstance(val, torch.Tensor):
                    data[key] = val.to(device)

            name = data.get("name", [f"sample_{i}"])
            name = name[0] if isinstance(name, list) else name

            print(f"\n[{i+1}/{total}] Processing: {name}")

            observation = forward_op([data["pathology"], data["mask"]])

            # Run inference
            print("  Running DAPS inference...")
            recon = algo.inference(observation, num_samples=1)

            # Save result
            save_reconstruction(recon, name, output_path, data["orig_path"], data["affine"])

            # Cleanup
            del observation, recon
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nDone! Results saved to {output_path}")


def run_refine(input_path, synthsr_path, output_path, prior_path, synthseg_path, device="cuda", num_samples=None):
    """
    Run image refinement/denoising.

    Uses Synthsr dataset and Refinement forward operator.

    Args:
        input_path: Path to original brain images
        synthsr_path: Path to SynthSR enhanced images (runs SynthSR if files missing)
        output_path: Path to save reconstructions
        prior_path: Path to pretrained model checkpoint
        synthseg_path: Path to SynthSeg segmentations directory (runs SynthSeg if files missing)
        device: Computing device
        num_samples: Limit number of samples to process (None = all)
    """
    from .training.dataset import Synthsr
    from .inverse_problems.refinement import Refinement

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(output_path, exist_ok=True)
    torch.manual_seed(0)

    # Ensure synthseg segmentations are available (runs SynthSeg if missing)
    os.makedirs(synthseg_path, exist_ok=True)
    print("Ensuring SynthSeg segmentations are available...")
    ensure_synthseg_available(input_path, synthseg_path)

    # Ensure synthsr outputs are available (runs SynthSR if missing)
    os.makedirs(synthsr_path, exist_ok=True)
    print("Ensuring SynthSR outputs are available...")
    ensure_synthsr_available(input_path, synthsr_path)

    print(f"Using device: {device}")
    print("Loading model...")
    net = load_model(prior_path, device, resolution=176, use_fp16=True)

    print("Setting up forward operator...")
    forward_op = Refinement(device=device)

    print("Creating DAPS algorithm...")
    algo = create_daps_algorithm(forward_op, net, task="refine")

    print("Loading dataset...")
    dataset = Synthsr(
        root=input_path,
        synthseg_root=synthseg_path,
        synthsr_root=synthsr_path,
        resolution=176,
        training=False,
    )
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

    total = len(dataset) if num_samples is None else min(num_samples, len(dataset))
    print(f"Processing {total} images...")
    for i, data in enumerate(dataloader):
        if num_samples is not None and i >= num_samples:
            break
        if isinstance(data, dict):
            for key, val in data.items():
                if isinstance(val, torch.Tensor):
                    data[key] = val.to(device)

            name = data.get("name", [f"sample_{i}"])
            name = name[0] if isinstance(name, list) else name

            print(f"\n[{i+1}/{total}] Processing: {name}")

            observation = forward_op([[data['original'], data['synthsr']]]).detach()

            # Run inference
            print("  Running DAPS inference...")
            recon = algo.inference(observation, num_samples=1)

            # Save result
            save_reconstruction(recon, name, output_path, data["orig_path"], data["affine"])

            # Cleanup
            del observation, recon
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nDone! Results saved to {output_path}")


def save_reconstruction(recon, name, output_path, original_path, affine, task=None):
    # Load original image
    orig_nii = nib.load(original_path[0])
    orig_img = orig_nii.get_fdata()
    
    # Convert from model range [-1, 1] to [0, 1]
    recon = (recon + 1.0) / 2.0
    orig_shape = np.array(orig_img.shape[:3])
    mni_affine = affine[0]
    
    if task == "sr":
        out_shape = tuple(recon.shape[-3:])
        print(f"  SR output shape: {out_shape} (original was {tuple(orig_shape)})")

        # high-res MNI → original-res MNI
        scale = orig_shape / np.array(out_shape)

        # scale matrix
        S = torch.eye(4, device=recon.device, dtype=recon.dtype)
        S[0, 0] = scale[0]
        S[1, 1] = scale[1]
        S[2, 2] = scale[2]

        mni_affine = affine[0].to(dtype=recon.dtype, device=recon.device)

        # output → original voxels 
        A = torch.linalg.inv(mni_affine) @ S
        grid = affine_grid(
            A,
            out_shape,
            jitter=False
        ).float()[None, ...]

        img_recon = grid_pull_pytorch(
            recon,
            grid,
            bound='zeros',
            background_value=0,
            interpolation='linear'
        )

        img_recon = img_recon.cpu().squeeze().numpy()

        # output affine: same orientation as original, smaller voxels
        orig_affine = orig_nii.affine.copy()
        out_affine = orig_affine.copy()

        for i in range(3):
            out_affine[:3, i] *= scale[i]

    
    else:
        # For inpaint/refine: resample to exact original space
        out_shape = tuple(orig_shape)
        A = torch.linalg.inv(affine[0])
        grid = affine_grid(A.type(recon.dtype), out_shape, jitter=False).float()[None, ...]
        img_recon = grid_pull_pytorch(recon, grid, bound='zeros', background_value=0, interpolation='linear')
        img_recon = img_recon.cpu().squeeze().numpy()
        out_affine = orig_nii.affine
    
    # Define background mask
    bg_mask = img_recon < 1e-2
    fg_mask = ~bg_mask
    
    # Calculate percentiles only on foreground
    if fg_mask.any():
        recon_fg = img_recon[fg_mask]
        orig_fg = orig_img[orig_img > np.percentile(orig_img, 5)]
        
        recon_p5, recon_p95 = np.percentile(recon_fg, [5, 95])
        orig_p5, orig_p95 = np.percentile(orig_fg, [5, 95])
        
        fg_rescaled = (recon_fg - recon_p5) / (recon_p95 - recon_p5 + 1e-8)
        fg_rescaled = fg_rescaled * (orig_p95 - orig_p5) + orig_p5
        fg_rescaled = np.clip(fg_rescaled, 0, orig_img.max())
        
        img_recon[fg_mask] = fg_rescaled
    
    img_recon[bg_mask] = 0
    
    # Create NIfTI
    out_nii = nib.Nifti1Image(img_recon.astype(np.float32), out_affine)
    out_nii.header['scl_slope'] = 1.0
    out_nii.header['scl_inter'] = 0.0
    
    out_file = os.path.join(output_path, f"{name}_recon.nii.gz")
    nib.save(out_nii, out_file)
    print(f"  Saved: {out_file}")
