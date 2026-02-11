# A universal diffusion prior for inverse problems in brain MRI: application to super-resolution and lesion inpainting

Diffusion models have recently emerged as powerful generative models in medical imaging. However, it remains a major challenge to combine these data-driven models with domain knowledge to guide brain imaging problems. In neuroimaging, Bayesian inverse problems have long provided a successful framework for inference tasks, where incorporating domain knowledge of the imaging process enables robust performance without requiring extensive training data. However, the anatomical modeling component of these approaches typically relies on classical mathematical priors that often fail to capture the complex structure of brain anatomy. In this work, we present the first general-purpose application of diffusion models as priors for solving a wide range of medical imaging inverse problems. Our approach leverages a score-based diffusion prior trained extensively on diverse brain MRI data, paired with flexible forward models that capture common image processing tasks such as super-resolution, bias field correction, inpainting, and combinations thereof. We further demonstrate how our framework can refine outputs from existing deep learning methods to improve anatomical fidelity. Extensive experiments on heterogeneous clinical and low-field scans acquired with portable devices, as well as research MRI data, show that our method achieves state-of-the-art performance producing consistent, high-quality solutions without requiring paired training datasets or model finetuning. These results highlight the potential for our diffusion prior framework to serve as a versatile, out-of-the box tool for a range of brain MRI analysis tasks.

<div align="center">
<img src="https://github.com/alawryaguila/dmprior/blob/master/dmprior/figures/framework.png" width="800px">
</div>

## Installation

### Prerequisites
- Python 3.11 or higher
- CUDA-capable GPU
- Tested on Linux

### Navigate to Repository

```bash
cd /path/to/folder
```
### Download prior weights

Download pretrained weights from [https://huggingface.co/alawryaguila/dmprior](https://huggingface.co/alawryaguila/dmprior) and place them in the `dmprior/priors/` directory. There are 4 different prior options available:

- `multicontrast.pt` - Multi-contrast model (T1, T2, FLAIR)
- `T1w_only.pt` - T1-weighted only model
- `T2w_only.pt` - T2-weighted only model
- `flair_only.pt` - FLAIR only model

### Install Dependencies

```bash
pip install -e .
```


**Note:** PyTorch with CUDA must be installed separately:
```bash
pip install torch==2.4.1+cu121 torchvision==0.19.1+cu121 --index-url https://download.pytorch.org/whl/cu121
```

## Usage


After installing the package (`pip install -e .`), use the `dmprior` command:

**Super-resolution with bias field correction:**
```bash
dmprior sr -i /path/to/LR/images -o /path/to/output -p /path/to/checkpoint.pt -s /path/to/synthseg
```

**Inpainting (lesion filling):**
```bash
dmprior inpaint -i /path/to/images -m /path/to/masks -o /path/to/output -p /path/to/checkpoint.pt -s /path/to/synthseg
```

**Refinement (denoising with SynthSR guidance):**
```bash
dmprior refine -i /path/to/original -r /path/to/synthsr -o /path/to/output -p /path/to/checkpoint.pt -s /path/to/synthseg
```

**CLI options:**
| Option | Description |
|--------|-------------|
| `-i, --input` | Path to input images directory |
| `-o, --output` | Path to output directory |
| `-p, --prior` | Path to pretrained model checkpoint (.pt) |
| `-s, --synthseg` | Path to SynthSeg segmentations directory (runs SynthSeg if files missing) |
| `-m, --mask` | Path to masks directory (inpainting only) |
| `-r, --synthsr` | Path to SynthSR images (refinement only) |
| `-n, --num_samples` | Limit number of samples to process (default: all) |
| `--device` | Device to use (default: cuda) |

---

## Citation

Please cite: 
```
@misc{aguila2025deepgenerativepriors3d,
      title={Deep generative priors for 3D brain analysis}, 
      author={Ana Lawry Aguila and Dina Zemlyanker and You Cheng and Sudeshna Das and Daniel C. Alexander and Oula Puonti and Annabel Sorby-Adams and W. Taylor Kimberly and Juan Eugenio Iglesias},
      year={2025},
      eprint={2510.15119},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2510.15119}, 
}
```


## Repository Structure

```
dmprior/
├── models/                       # Neural network architectures
│   ├── precond.py               # EDM preconditioning wrapper
│   ├── unets.py                 # 3D U-Net architectures
│   ├── ddpm.py                  # DDPM model implementations
│   ├── modules.py               # Network building blocks
│   ├── nn.py                    # Basic neural network layers
│   └── fp16_util.py             # Mixed precision utilities
│
├── training/                     # Training and algorithms
│   ├── dataset.py               # Dataset loaders (Braindataset, BrainClinical, etc.)
│   ├── daps_algorithm.py        # DAPS inference algorithm
│   └── loss.py                  # EDM loss functions
│
├── inverse_problems/             # Forward models
│   ├── base.py                  # Base operator class
│   ├── restore.py               # Super-resolution model (Restore, RestoreBias)
│   ├── inpaint.py               # Inpainting model
│   └── refinement.py            # Refinement model
│
├── utils/                        # Utility functions
│   ├── scheduler.py             # Noise schedulers
│   ├── diffusion.py             # Diffusion utilities
│   ├── helper.py                # General helpers (logging, EMA, etc.)
│   ├── persistence.py           # Model saving/loading utilities
│   └── misc.py                  # Miscellaneous utilities
│
├── priors/                       # Pretrained model checkpoints
│   ├── multicontrast.pt         # Multi-contrast model
│   ├── T1w_only.pt              # T1-weighted only model
│   ├── T2w_only.pt              # T2-weighted only model
│   └── flair_only.pt            # FLAIR only model
│
├── figures/                      # Documentation figures
│
├── cli.py                        # dmprior CLI entry point
├── inference.py                  # CLI inference functions
├── install.sh                    # Installation script
├── pyproject.toml                # Package configuration (pip install -e .)
├── requirements.txt              # Python dependencies
└── env.yaml                      # Conda environment specification
```




