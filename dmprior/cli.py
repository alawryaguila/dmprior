#!/usr/bin/env python
"""
dmprior - Deep generative priors for 3D brain MRI inverse problems.

Examples:
    dmprior sr -i /path/to/LR -o /results -p /checkpoint.pt -s /synthseg
    dmprior inpaint -i /images -m /masks -o /results -p /checkpoint.pt -s /synthseg
    dmprior --help
"""
import click
import functools


# Shared options for all commands
def common_options(f):
    @click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True),
                  help="Path to input images (directory)")
    @click.option("--output", "-o", "output_path", required=True, type=click.Path(),
                  help="Path to output directory")
    @click.option("--prior", "-p", "prior_path", required=True, type=click.Path(exists=True),
                  help="Path to pretrained model checkpoint (.pt)")
    @click.option("--synthseg", "-s", "synthseg_path", required=True, type=click.Path(),
                  help="Path to SynthSeg segmentations directory (runs SynthSeg if files missing)")
    @click.option("--device", default="cuda", help="Device (default: cuda)")
    @click.option("--num_samples", "-n", default=None, type=int,
                  help="Limit number of samples to process (default: all)")
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        return f(*args, **kwargs)
    return wrapper


@click.group()
@click.version_option(version="0.1.0", prog_name="dmprior")
def cli():
    """
    dmprior - Deep generative priors for 3D brain MRI inverse problems.

    Uses diffusion models trained on brain MRI to solve inverse problems
    via the DAPS (Diffusion Posterior Sampling) algorithm.

    MNI affines are computed automatically using SynthSeg (requires FreeSurfer).

    \b
    Tasks:
      sr       - Super-resolution with bias field correction
      inpaint  - Fill in lesioned/masked regions
      refine   - Denoise and enhance image quality

    \b
    Examples:
      dmprior sr -i /data/LR -o /results -p /model.pt
      dmprior inpaint -i /images -m /masks -o /results -p /model.pt
      dmprior refine -i /original -s /synthsr -o /results -p /model.pt

    \b
    Required inputs:
      -i  Input directory containing .nii.gz brain images
      -o  Output directory for reconstructed images
      -p  Pretrained diffusion model checkpoint (.pt file)

    \b
    Requirements:
      FreeSurfer must be sourced for mri_synthseg command.
    """
    pass


@cli.command()
@common_options
def sr(input_path, output_path, prior_path, synthseg_path, device, num_samples):
    """Super-resolution with bias field correction."""
    click.echo(f"SR: {input_path} -> {output_path}")
    from .inference import run_sr
    run_sr(input_path, output_path, prior_path, synthseg_path, device=device, num_samples=num_samples)


@cli.command()
@common_options
@click.option("--mask", "-m", "mask_path", required=True, type=click.Path(exists=True),
              help="Path to masks directory")
def inpaint(input_path, output_path, prior_path, synthseg_path, device, num_samples, mask_path):
    """Inpainting with lesion masks."""
    click.echo(f"Inpaint: {input_path} -> {output_path}")
    from .inference import run_inpaint
    run_inpaint(input_path, mask_path, output_path, prior_path, synthseg_path, device=device, num_samples=num_samples)


@cli.command()
@common_options
@click.option("--synthsr", "-r", "synthsr_path", required=True, type=click.Path(),
              help="Path to SynthSR enhanced images directory (runs SynthSR if files missing)")
def refine(input_path, output_path, prior_path, synthseg_path, device, num_samples, synthsr_path):
    """Image refinement/denoising using SynthSR guidance."""
    click.echo(f"Refine: {input_path} -> {output_path}")
    from .inference import run_refine
    run_refine(input_path, synthsr_path, output_path, prior_path, synthseg_path, device=device, num_samples=num_samples)


def main():
    cli()


if __name__ == "__main__":
    main()
