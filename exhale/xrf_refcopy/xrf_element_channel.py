"""Saved maps and cluster measurements for one elemental XRF channel."""

import numpy as np
import pandas as pd


class ElementChannel:
    """
    Represents a single element channel (e.g. Ca, Cu, Fe, Zn) for one XRF sample.

    Attributes
    ----------
    name : str
        Element name (e.g. 'Ca').
    raw : np.ndarray
        Raw intensity image as loaded from file.
    log_image : np.ndarray
        Optional legacy log-transformed image.
    cluster_labels : np.ndarray
        Labelled image of detected clusters.
    cluster_df : pd.DataFrame
        Per-cluster properties (area, mean_intensity, centroid).
    intensity_thresholds : np.ndarray
        Thresholds used by the clustering method.
    _processed : bool
        Whether clustering results are available.
    """

    def __init__(self, name: str, raw: np.ndarray):
        self.name = name
        self.raw = raw
        self.log_image: np.ndarray | None = None
        self.cluster_labels: np.ndarray | None = None
        self.cluster_df: pd.DataFrame | None = None
        self.intensity_thresholds: np.ndarray | None = None
        self._processed = False

    @property
    def is_processed(self) -> bool:
        return self._processed
