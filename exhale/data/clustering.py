"""Clustering method identities, defaults and immutable batch inputs."""

from dataclasses import dataclass

from .source_refs import ElementRef

TEXTURE_HYSTERESIS_METHOD = "texture-hysteresis"
OTSU_METHOD = "otsu"
TRIANGLE_METHOD = "triangle"
DEFAULT_CLUSTERING_METHOD = TEXTURE_HYSTERESIS_METHOD
# The chooser and the analysis fallback use the same order.
CLUSTERING_METHOD_NAMES = {
    TEXTURE_HYSTERESIS_METHOD: "Texture + hysteresis",
    OTSU_METHOD: "Otsu",
    TRIANGLE_METHOD: "Triangle",
}
CLUSTERING_METHOD_IDS = tuple(CLUSTERING_METHOD_NAMES)
DEFAULT_MINIMUM_CLUSTER_SIZE = 3
CLUSTERING_OPTION_DEFAULTS = {
    TEXTURE_HYSTERESIS_METHOD: {
        "low_percentile": 95.0,
        "high_percentile": 98.0,
        "texture_percentile": 99.0,
        "texture_sigma": 1.0,
    },
    OTSU_METHOD: {"histogram_bins": 256},
    TRIANGLE_METHOD: {"histogram_bins": 256},
}


@dataclass(frozen=True)
class ClusteringJob:
    """One sample's enabled maps, captured before execution starts."""

    sample_id: str
    sample_name: str
    refs: tuple[ElementRef, ...]
    names: tuple[str, ...]
    keys: tuple[str, ...]


def clustering_job(project, sample):
    """Use every enabled sample element, in stable name order."""
    channels = sorted(
        sample.effective_channels(project.project_channels).values(),
        key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
    )
    return ClusteringJob(
        sample.sample_id,
        sample.name,
        tuple(channel.ref for channel in channels),
        tuple(channel.name for channel in channels),
        tuple(channel.key for channel in channels),
    )
