"""Numerical helpers for legacy region and tissue measurements."""

import numpy as np
import pandas as pd
from skimage import measure
from skimage.segmentation import expand_labels

# =============================================================================
# Image transformation
# =============================================================================


def log_transform(img: np.ndarray) -> np.ndarray:
    """
    Log-transform inspired by Fiji's 'Log' function.

    Scales the image to [0, 255] using a logarithmic curve, subtracts the
    mean, and clips negative values to zero. Preserves the input dtype.
    Non-finite pixels are excluded from scaling and remain NaN in the output.

    Parameters
    ----------
    img : np.ndarray
        Raw intensity image (any numeric dtype).

    Returns
    -------
    np.ndarray
        Transformed image, same dtype as input.
    """
    img = np.asarray(img)
    valid = np.isfinite(img)
    values = img[valid]
    if not values.size:
        raise ValueError("Element map contains no finite intensities")
    if np.any(values <= -1):
        raise ValueError("Log transformation requires intensities greater than -1")
    if np.all(values == 0):
        transformed = np.zeros_like(values)
    else:
        peak = values.max()
        if peak == 0:
            raise ValueError("Cannot log-scale an element map with maximum intensity zero")
        c = 255 / np.log1p(peak)
        transformed = c * np.log1p(values.astype(np.float32))
        transformed = np.clip(transformed - transformed.mean(), 0, None)
    result = np.zeros_like(img)
    result[valid] = transformed.astype(img.dtype)
    if not valid.all():
        result[~valid] = np.nan
    return result


# =============================================================================
# Label / mask operations
# =============================================================================


def create_membrane(
    labels_nuclei: np.ndarray,
    expansion_size: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand nucleus labels and derive a membrane ring.

    Returns
    -------
    expanded_labels : labels grown by *expansion_size* pixels
    membrane_labels : ring between expanded and original labels
    """
    expanded = expand_labels(labels_nuclei, distance=expansion_size)
    membrane = expanded - labels_nuclei
    return expanded, membrane


def draw_filtered_labels(
    labels: np.ndarray, df: pd.DataFrame, label_col: str = "label"
) -> np.ndarray:
    """
    Zero out any region in `labels` whose ID is not present in `df`.

    Parameters
    ----------
    labels : np.ndarray
        Integer label image (e.g. from skimage.measure.label).
    df : pd.DataFrame
        DataFrame containing a column of label IDs to keep.
    label_col : str
        Name of the column in `df` that holds label IDs.

    Returns
    -------
    np.ndarray
        Filtered label image; same shape and dtype as `labels`.
    """
    mask = np.isin(labels, df[label_col])
    filtered = np.zeros_like(labels)
    filtered[mask] = labels[mask]
    return filtered


def filter_labels_by_intensity(
    labels: np.ndarray, raw: np.ndarray, min_area: int = 1, intensity_thresh: float | None = None
) -> np.ndarray:
    """
    Keep only labelled regions that exceed an area and intensity threshold.

    If `intensity_thresh` is None, defaults to mean + std of `raw`.

    Parameters
    ----------
    labels : np.ndarray
        Integer label image.
    raw : np.ndarray
        Intensity image used for thresholding.
    min_area : int
        Minimum region area in pixels.
    intensity_thresh : float | None
        Minimum mean intensity. Defaults to raw.mean() + raw.std().

    Returns
    -------
    np.ndarray
        Filtered label image.
    """
    if intensity_thresh is None:
        intensity_thresh = raw.mean() + raw.std()

    df = pd.DataFrame(
        measure.regionprops_table(labels, raw, properties=("label", "area", "mean_intensity"))
    )
    keep = df[(df["mean_intensity"] > intensity_thresh) & (df["area"] > min_area)]
    return draw_filtered_labels(labels, keep)


# =============================================================================
# Region properties
# =============================================================================
