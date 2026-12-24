"""Alternative alignment sources for SR, all returning atlas-to-scan voxel maps."""

from importlib.resources import as_file, files
from pathlib import Path

import numpy as np

from .mni import MNI_ATLAS_AFFINE


def select_mode(synthseg_path, affine_path, register, already_mni):
    modes = [name for name, enabled in (
        ("synthseg", synthseg_path is not None), ("affine", affine_path is not None),
        ("register", register), ("already-mni", already_mni),
    ) if enabled]
    if len(modes) != 1:
        raise ValueError("Choose exactly one of --synthseg, --affine, --register-intensity, or --already-mni.")
    if synthseg_path == "" or affine_path == "":
        raise ValueError("The selected alignment option requires a nonempty path.")
    return modes[0]


def _checked_affine(matrix, label):
    if (matrix.shape != (4, 4) or matrix.dtype.kind not in "fiu"
            or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[3], [0, 0, 0, 1])):
        raise ValueError(f"{label}: expected a finite real 4×4 affine with last row [0, 0, 0, 1].")
    with np.errstate(over="ignore"):
        matrix = matrix.astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label}: affine entries must be finite in float64.")
    try:
        if np.isfinite(np.linalg.inv(matrix)).all():
            return matrix
    except np.linalg.LinAlgError:
        pass
    raise ValueError(f"{label}: affine is not invertible.")


def load_scan_affines(input_path, scans, affine_path):
    """Resolve a single .npy or matching <relative-NIfTI-path>.npy files."""
    root, supplied = Path(input_path), Path(affine_path)
    directory_input = root.is_dir()
    if directory_input and not supplied.is_dir():
        raise ValueError("--affine must be a directory when --input is a directory.")
    matrices = {}
    for scan in scans:
        path = supplied / (str(Path(scan).relative_to(root)) + ".npy") if directory_input else supplied
        if not path.is_file() or path.suffix != ".npy":
            raise ValueError(f"Expected a .npy affine for {scan} at {path}.")
        try:
            with path.open("rb") as file:
                matrix = np.lib.format.read_array(file, allow_pickle=False)
        except (OSError, ValueError, EOFError) as error:
            raise ValueError(f"Could not load affine {path}: {error}") from error
        matrices[str(scan)] = _checked_affine(matrix, str(path))
    return matrices


def already_mni_affine(scan_affine):
    """Map through the common MNI world space without estimating registration."""
    return np.linalg.solve(_checked_affine(scan_affine, "Scan NIfTI affine"), MNI_ATLAS_AFFINE)


class IntensityRegistration:
    """Fit a fixed-reference to moving-scan pull transform once per scan."""

    @classmethod
    def from_mni305(cls):
        resource = files("dmprior").joinpath("assets", "average305_t1_tal_lin.mnc.gz")
        if not resource.is_file():
            raise ValueError("Bundled MNI305 atlas is missing; reinstall dmprior.")
        with as_file(resource) as path:
            return cls(path)

    def __init__(self, reference_path):
        import nibabel as nib
        import SimpleITK as sitk

        path = Path(reference_path)
        try:
            image = nib.load(path)
            self.sitk = sitk
            self.fixed = self._image(image.get_fdata(dtype=np.float32), image.affine)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
            raise ValueError(f"Invalid registration reference {path}: {error}") from error

    def _image(self, data, affine):
        if data.ndim != 3 or min(data.shape) < 4 or not np.isfinite(data).all() or data.min() == data.max():
            raise ValueError("Registration requires a finite, nonconstant 3D image with at least four voxels per axis.")
        affine = _checked_affine(affine, "NIfTI affine")
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        direction = affine[:3, :3] / spacing
        if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
            raise ValueError("Registration requires a NIfTI voxel grid without shear.")
        # Both in-memory ITK images use the NIfTI RAS coordinates numerically.
        image = self.sitk.GetImageFromArray(np.asarray(data, dtype=np.float32).transpose(2, 1, 0))
        image.SetSpacing(tuple(spacing))
        image.SetDirection(tuple(direction.ravel()))
        image.SetOrigin(tuple(affine[:3, 3]))
        return image

    def __call__(self, data, scan_affine):
        sitk = self.sitk
        moving = self._image(data, scan_affine)
        rigid = sitk.CenteredTransformInitializer(
            self.fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )

        method = sitk.ImageRegistrationMethod()
        method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
        method.SetMetricSamplingStrategy(method.REGULAR)
        method.SetMetricSamplingPercentage(0.25, seed=42)
        method.SetInterpolator(sitk.sitkLinear)
        method.SetOptimizerAsRegularStepGradientDescent(learningRate=1, minStep=0.005, numberOfIterations=100)
        method.SetOptimizerScalesFromPhysicalShift()
        # Keep at least four voxels per axis in the coarsest level.
        factors = [factor for factor in (4, 2, 1) if min(*moving.GetSize(), *self.fixed.GetSize()) >= 4 * factor]
        method.SetShrinkFactorsPerLevel(factors)
        method.SetSmoothingSigmasPerLevel([factor / 2 if factor > 1 else 0 for factor in factors])
        method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        method.SetInitialTransform(rigid, inPlace=True)
        method.Execute(self.fixed, moving)
        transform = sitk.AffineTransform(rigid.GetMatrix(), rigid.GetTranslation(), rigid.GetCenter())
        method.SetInitialTransform(transform, inPlace=True)
        method.Execute(self.fixed, moving)

        # ITK uses R @ (x - center) + center + translation, in physical space.
        linear = np.array(transform.GetMatrix()).reshape(3, 3)
        center = np.asarray(transform.GetCenter())
        world = np.eye(4)
        world[:3, :3] = linear
        world[:3, 3] = center + transform.GetTranslation() - linear @ center
        if (method.GetMetricNumberOfValidPoints() == 0
                or not np.isfinite(method.GetMetricValue()) or np.linalg.det(linear) <= 0):
            raise ValueError("Intensity registration did not produce a valid alignment.")
        mapping = np.linalg.solve(scan_affine, world @ MNI_ATLAS_AFFINE)
        return _checked_affine(mapping, "Estimated atlas-to-scan affine")
