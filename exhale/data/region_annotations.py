"""Sample-local categorical label maps shared by analysis and viewing."""

from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from tifffile import TiffFile, imwrite

from ..fileio import publish_file


@dataclass(frozen=True)
class RegionAnnotation:
    """Keep immutable labels and their stable project identity."""

    annotation_id: str
    name: str
    labels: np.ndarray = field(repr=False, compare=False)


def _read_labels(path, shape):
    with TiffFile(path) as image:
        if len(image.pages) != 1:
            raise ValueError("Choose a single-page label TIFF.")
        labels = image.pages[0].asarray()
    if labels.ndim != 2 or labels.dtype.kind not in "biu":
        raise ValueError("Region labels must be a two-dimensional integer image.")
    if shape is not None and labels.shape != shape:
        raise ValueError(f"The annotation is {labels.shape} pixels; the sample uses {shape}.")
    if not labels.size or labels.min() < 0 or labels.max() > np.iinfo(np.uint32).max:
        raise ValueError("Region labels must be non-negative 32-bit integers.")
    labels = labels.astype(np.uint32, copy=False)
    labels.flags.writeable = False
    return labels


def _annotation_path(project_dir, annotation_id):
    if not isinstance(annotation_id, str):
        raise ValueError("Invalid annotation identity.")
    return Path(project_dir) / "region-annotations" / f"{UUID(annotation_id).hex}.tif"


def import_annotation(path, shape, project_dir):
    """Copy a label TIFF onto the sample grid and publish its project sidecar."""
    if shape is None:
        raise ValueError("The sample needs an element map before importing annotations.")
    annotation = RegionAnnotation(uuid4().hex, Path(path).stem, _read_labels(path, shape))
    save_annotation(annotation, project_dir)
    return annotation


def save_annotation(annotation, project_dir):
    """Write the immutable labels to a project directory if they are absent."""
    path = _annotation_path(project_dir, annotation.annotation_id)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with publish_file(path, prefix=".annotation-") as staging:
            imwrite(staging, annotation.labels, photometric="minisblack")


def load_annotation(annotation_id, name, shape, project_dir):
    """Restore labelled pixels with the identity recorded by the project."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Invalid annotation name.")
    labels = _read_labels(_annotation_path(project_dir, annotation_id), shape)
    return RegionAnnotation(annotation_id, name, labels)
