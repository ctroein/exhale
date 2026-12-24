"""Project-owned presentation settings for reusable matrix plots."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from .matrixpalettes import MATRIX_PALETTE_KEYS

ELEMENT_CORRELATIONS = "element_correlations"
SAMPLE_SIMILARITIES = "sample_similarities"
CLUSTER_DISTANCES = "cluster_distances"
PCA_MAP = "pca_map"
PCA_SCREE = "pca_scree"
ELEMENT_SCATTER = "element_scatter"
IMAGE_VIEW = "image_view"
MATRIX_PLOT_KEYS = (
    IMAGE_VIEW,
    PCA_SCREE,
    ELEMENT_SCATTER,
    ELEMENT_CORRELATIONS,
    SAMPLE_SIMILARITIES,
    CLUSTER_DISTANCES,
    PCA_MAP,
)


@dataclass(frozen=True)
class PcaSettings:
    """Project choices for the input and scaling of element PCA."""

    center: bool = False
    scale: bool = True
    cluster_masks: bool = False

    def __post_init__(self):
        if not all(
            isinstance(value, bool) for value in (self.center, self.scale, self.cluster_masks)
        ):
            raise TypeError("PCA options must be true or false")


class CorrelationMethod(StrEnum):
    """Coefficients shown in the element correlation matrix."""

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    SPLIT = "split"
    MANDERS = "manders"

    @property
    def label(self) -> str:
        return {
            CorrelationMethod.PEARSON: "Pearson r",
            CorrelationMethod.SPEARMAN: "Spearman ρ",
            CorrelationMethod.SPLIT: "Pearson r above, Spearman ρ below",
            CorrelationMethod.MANDERS: "Manders fraction (row signal in column clusters)",
        }[self]


class CorrelationRegion(StrEnum):
    """Spatial support for element correlations."""

    FULL_MAP = "full-map"
    CLUSTER_UNION = "cluster-union"
    REVIEWED_NUCLEI = "reviewed-nuclei"

    @property
    def label(self) -> str:
        return {
            CorrelationRegion.FULL_MAP: "Full map",
            CorrelationRegion.CLUSTER_UNION: "Cluster union",
            CorrelationRegion.REVIEWED_NUCLEI: "Reviewed nuclei",
        }[self]


def dimension_from_json(value, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Figure {name} must be a number or null")
    value = float(value)
    if not 10.0 <= value <= 2000.0:
        raise ValueError(f"Figure {name} must be between 10 and 2000 mm")
    return value


@dataclass
class MatrixPublicationSettings:
    """Store publication typography shared by all project matrix plots."""

    font_family: str = ""
    font_size: float = 10.0

    def to_json(self) -> dict:
        return {
            "font_family": self.font_family,
            "font_size": self.font_size,
        }

    def apply_json(self, state: dict) -> None:
        font_family = state.get("font_family", self.font_family)
        font_size = state.get("font_size", self.font_size)
        if not isinstance(font_family, str):
            raise TypeError("Matrix font family must be a string")
        if isinstance(font_size, bool) or not isinstance(font_size, (int, float)):
            raise TypeError("Matrix font size must be a number")
        font_size = float(font_size)
        if not 4.0 <= font_size <= 72.0:
            raise ValueError("Matrix font size must be between 4 and 72 pt")
        self.font_family = font_family
        self.font_size = font_size

    def reset(self) -> None:
        self.font_family = ""
        self.font_size = 10.0


@dataclass
class MatrixPlotSettings:
    """Store the project-specific choices for one kind of matrix plot."""

    palette: str = "magnolia"
    show_values: bool = True
    show_secondary: bool = False
    normalize_to_random: bool = False
    distance_percentile: bool = False
    distance_pixels: bool = False
    distance_coincidence: bool = False
    coincidence_radius_px: float = 3.0
    distance_secondary: str = "none"
    decimals: int = 2
    color_bar_position: str = "right"
    width_mm: float | None = None
    height_mm: float | None = None
    cell_borders: bool = False
    dpi: int = 300
    default_palette: str = field(default="magnolia", repr=False, compare=False)
    correlation_method: CorrelationMethod = CorrelationMethod.PEARSON
    correlation_masks: bool = False
    correlation_region: CorrelationRegion = CorrelationRegion.FULL_MAP

    def to_json(self) -> dict:
        state = {
            "palette": self.palette,
            "show_values": self.show_values,
            "show_secondary": self.show_secondary,
            "normalize_to_random": self.normalize_to_random,
            "distance_percentile": self.distance_percentile,
            "distance_pixels": self.distance_pixels,
            "distance_secondary": self.distance_secondary,
            "decimals": self.decimals,
            "color_bar_position": self.color_bar_position,
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "cell_borders": self.cell_borders,
            "dpi": self.dpi,
        }
        if self.correlation_method != CorrelationMethod.PEARSON:
            state["correlation_method"] = self.correlation_method.value
        if self.correlation_masks:
            state["correlation_masks"] = True
        if self.correlation_region is not CorrelationRegion.FULL_MAP:
            state["correlation_region"] = self.correlation_region.value
        if self.distance_coincidence:
            state["distance_coincidence"] = True
        if self.coincidence_radius_px != 3.0:
            state["coincidence_radius_px"] = self.coincidence_radius_px
        return state

    def apply_json(self, state: dict) -> None:
        palette = state.get("palette", self.palette)
        show_values = state.get("show_values", self.show_values)
        show_secondary = state.get("show_secondary", self.show_secondary)
        normalize_to_random = state.get("normalize_to_random", self.normalize_to_random)
        distance_pixels = state.get("distance_pixels", self.distance_pixels)
        distance_coincidence = state.get("distance_coincidence", self.distance_coincidence)
        coincidence_radius = state.get("coincidence_radius_px", self.coincidence_radius_px)
        if not isinstance(distance_coincidence, bool):
            raise TypeError("Cluster coincidence visibility must be true or false")
        if (
            isinstance(coincidence_radius, bool)
            or not isinstance(coincidence_radius, (int, float))
            or not 0.1 <= coincidence_radius <= 1000
        ):
            raise ValueError("Cluster coincidence radius must be between 0.1 and 1000 pixels")
        if not isinstance(distance_pixels, bool):
            raise TypeError("Matrix pixel distances must be true or false")
        distance_percentile = state.get("distance_percentile", self.distance_percentile)
        if not isinstance(distance_percentile, bool):
            raise TypeError("Matrix percentile visibility must be true or false")
        distance_secondary = state.get("distance_secondary", self.distance_secondary)
        if distance_secondary == "null":
            distance_secondary = "none"
        if distance_secondary not in ("none", "observed"):
            raise ValueError("Unknown distance secondary value")
        decimals = state.get("decimals", self.decimals)
        color_bar_position = state.get("color_bar_position", self.color_bar_position)
        width_mm = dimension_from_json(state.get("width_mm", self.width_mm), "width")
        height_mm = dimension_from_json(state.get("height_mm", self.height_mm), "height")
        cell_borders = state.get("cell_borders", self.cell_borders)
        dpi = state.get("dpi", self.dpi)
        correlation_method = CorrelationMethod(
            state.get("correlation_method", self.correlation_method)
        )
        correlation_masks = state.get("correlation_masks", self.correlation_masks)
        correlation_region = CorrelationRegion(
            state.get("correlation_region", self.correlation_region)
        )
        if not isinstance(palette, str):
            raise TypeError("Matrix palette must be a string")
        if palette not in MATRIX_PALETTE_KEYS:
            raise ValueError("Unknown matrix palette")
        if not isinstance(show_values, bool):
            raise TypeError("Matrix value visibility must be true or false")
        if not isinstance(show_secondary, bool):
            raise TypeError("Matrix secondary-value visibility must be true or false")
        if not isinstance(correlation_masks, bool):
            raise TypeError("Cluster mask input must be true or false")
        if not isinstance(normalize_to_random, bool):
            raise TypeError("Matrix random normalization must be true or false")
        if not isinstance(decimals, int) or not 0 <= decimals <= 6:
            raise ValueError("Matrix decimal count must be between 0 and 6")
        if color_bar_position not in ("left", "right", "hidden"):
            raise ValueError("Unknown matrix color-bar position")
        if not isinstance(cell_borders, bool):
            raise TypeError("Matrix cell borders must be a boolean")
        if isinstance(dpi, bool) or not isinstance(dpi, int):
            raise TypeError("Matrix DPI must be an integer")
        if not 72 <= dpi <= 2400:
            raise ValueError("Matrix DPI must be between 72 and 2400")
        self.palette = palette
        self.show_values = show_values
        self.show_secondary = show_secondary
        self.normalize_to_random = normalize_to_random
        self.distance_percentile = distance_percentile
        self.distance_pixels = distance_pixels
        self.distance_coincidence = distance_coincidence
        self.coincidence_radius_px = float(coincidence_radius)
        self.distance_secondary = distance_secondary
        self.decimals = decimals
        self.color_bar_position = color_bar_position
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.cell_borders = cell_borders
        self.dpi = dpi
        self.correlation_method = correlation_method
        self.correlation_masks = correlation_masks
        self.correlation_region = correlation_region

    def reset(self) -> None:
        self.palette = self.default_palette
        self.show_values = True
        self.show_secondary = False
        self.normalize_to_random = False
        self.distance_percentile = False
        self.distance_pixels = False
        self.distance_coincidence = False
        self.coincidence_radius_px = 3.0
        self.distance_secondary = "none"
        self.decimals = 2
        self.color_bar_position = "right"
        self.width_mm = None
        self.height_mm = None
        self.cell_borders = False
        self.dpi = 300
        self.correlation_method = CorrelationMethod.PEARSON
        self.correlation_masks = False
        self.correlation_region = CorrelationRegion.FULL_MAP
