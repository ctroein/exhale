"""Automatic element clustering and parallel execution within one sample."""

import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label, median_filter
from skimage.filters import apply_hysteresis_threshold, threshold_otsu, threshold_triangle
from skimage.measure import regionprops_table

from ..data.clustering import (
    CLUSTERING_METHOD_NAMES,
    CLUSTERING_OPTION_DEFAULTS,
    DEFAULT_MINIMUM_CLUSTER_SIZE,
    OTSU_METHOD,
    TEXTURE_HYSTERESIS_METHOD,
)
from ..xrf_refcopy.xrf_element_channel import ElementChannel
from ..xrf_refcopy.xrf_sample_class import XRFSample

# Each texture task holds several full-size float arrays in addition to the map.
MAX_CLUSTERING_THREADS = 4


def _texture_foreground(image, valid, check_cancel, options):
    """Apply Tom's intensity hysteresis and relative-contrast texture intersection."""
    intensity = np.maximum(np.where(valid, image, 0), 0).astype(np.float64, copy=False)
    low_pct = options["low_percentile"]
    high_pct = options["high_percentile"]
    texture_pct = options["texture_percentile"]
    low, high = np.percentile(intensity[valid], (low_pct, high_pct))
    if high <= low:
        return np.zeros(image.shape, dtype=bool), np.array([low, high])

    existing = apply_hysteresis_threshold(intensity, low, high)
    smoothed = gaussian_filter(intensity, sigma=options["texture_sigma"])
    contrast = np.abs(smoothed - median_filter(smoothed, size=5))
    check_cancel()
    levels = np.unique(intensity[intensity > 0])
    floor = np.diff(levels).min() if levels.size > 1 else 0.01
    local_level = np.maximum(median_filter(intensity, size=20), 2 * floor)
    check_cancel()
    texture = contrast / local_level
    seed = np.percentile(texture[valid], texture_pct)
    return existing & (texture > seed) & valid, np.array([low, high, seed])


def cluster_channel(method_id, name, image, minimum, check_cancel, *, options=None):
    """Find foreground on a single map and measure its retained regions."""
    if image.ndim != 2 or not image.size:
        raise ValueError("Clustering requires a nonempty two-dimensional map.")
    if type(minimum) is not int or minimum < 1:
        raise ValueError("Minimum cluster size must be a positive integer.")
    options = CLUSTERING_OPTION_DEFAULTS[method_id] | (options or {})
    valid = np.isfinite(image)
    pixels = image[valid]
    if not pixels.size or pixels.min() == pixels.max():
        foreground = np.zeros(image.shape, dtype=bool)
        thresholds = np.array([], dtype=float)
    elif method_id == TEXTURE_HYSTERESIS_METHOD:
        if options["low_percentile"] >= options["high_percentile"]:
            raise ValueError("Low intensity percentile must be below high intensity percentile.")
        foreground, thresholds = _texture_foreground(image, valid, check_cancel, options)
        # Tom's seed filter uses 4-connectivity, followed by 8-connected labelling.
        seed_labels, _ = label(foreground)
        foreground &= np.bincount(seed_labels.ravel())[seed_labels] >= minimum
    else:
        threshold = threshold_otsu if method_id == OTSU_METHOD else threshold_triangle
        cutoff = threshold(pixels.astype(np.float64, copy=False), nbins=options["histogram_bins"])
        foreground = valid & (image > cutoff)
        thresholds = np.array([cutoff])
    check_cancel()

    labels, _ = label(foreground, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())
    too_small = sizes < minimum
    too_small[0] = False
    labels[too_small[labels]] = 0

    channel = ElementChannel(name, image)
    channel.intensity_thresholds = thresholds
    channel.cluster_labels = labels
    channel.cluster_df = pd.DataFrame(
        regionprops_table(labels, image, properties=("label", "area", "mean_intensity", "centroid"))
    )
    channel._processed = True
    return channel


@dataclass(frozen=True)
class ClusteringMethod:
    """Identify a runnable algorithm and assemble its parallel output in input order."""

    method_id: str
    name: str

    def compute(
        self,
        arrays,
        job,
        parameters,
        callback,
        *,
        progress=None,
        check_cancel=None,
        max_workers=None,
    ):
        """Run independent map tasks and publish progress from the calling thread."""
        minimum = parameters.method_options.get("min_cluster_size", DEFAULT_MINIMUM_CLUSTER_SIZE)
        total = len(arrays)
        if check_cancel is None:

            def check_cancel():
                pass

        def compute_element(key, name, array):
            check_cancel()
            try:
                return cluster_channel(
                    self.method_id,
                    name,
                    array,
                    minimum,
                    check_cancel,
                    options=parameters.method_options,
                )
            except ValueError as error:
                raise ValueError(f"{name} ({key}): {error}") from error

        def report(done, name):
            if progress is None:
                callback(f"Clustered {name}")
            else:
                progress(done, total, name)

        inputs = list(zip(job.keys, job.names, arrays, strict=True))
        channels = {}
        workers = min(total, max_workers or MAX_CLUSTERING_THREADS, os.cpu_count() or 1)
        if workers <= 1:
            for done, (key, name, array) in enumerate(inputs, 1):
                channels[key] = compute_element(key, name, array)
                report(done, name)
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                pending = {
                    pool.submit(compute_element, key, name, array): (key, name)
                    for key, name, array in inputs
                }
                while pending:
                    check_cancel()
                    finished, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    for future in finished:
                        key, name = pending.pop(future)
                        channels[key] = future.result()
                        report(len(channels), name)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

        sample = XRFSample(job.sample_name)
        sample.elements = {key: channels[key] for key, _, _ in inputs}
        return sample


CLUSTERING_METHODS = tuple(
    ClusteringMethod(method_id, name) for method_id, name in CLUSTERING_METHOD_NAMES.items()
)
RUNNABLE_METHODS = {method.method_id: method for method in CLUSTERING_METHODS}


def clustering_method(method_id):
    """Resolve the ID of an algorithm available for a new run."""
    try:
        return RUNNABLE_METHODS[method_id]
    except KeyError:
        raise ValueError(f"Clustering method is unavailable for new runs: {method_id!r}") from None
