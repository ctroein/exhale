"""Project-owned samples, files, and channel organization."""

from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .clustering import ABUNDANCE_DEFAULTS, DEFAULT_CLUSTERING_METHOD
from .constants import CONCENTRATION_UNITS
from .elementsettings import ElementSettingsDefaults
from .imagesettings import ImageSettings
from .plotsettings import (
    CLUSTER_DISTANCES,
    MATRIX_PLOT_KEYS,
    MatrixPlotSettings,
    MatrixPublicationSettings,
)
from .segmentation import (
    SegmentationOutput,
    SegmentationParameters,
    SegmentationPostprocessing,
    filter_segments,
    resize_segments,
    segment_areas,
)
from .segmentationediting import SegmentationEditSession
from .segmentationhistory import SegmentationCandidate, SegmentationHistory
from .segmentationref import SegmentationReference
from .source_refs import ElementRef, LoadedSource
from .tiffimport import infer_tiff_import


class DuplicateChannelError(ValueError):
    """A source channel key is already present in its target sample."""

    def __init__(self, sample_name: str, channel_key: str):
        self.sample_name = sample_name
        self.channel_key = channel_key
        super().__init__(f"Sample {sample_name!r} already has channel {channel_key!r}")


def shortest_unique_path_suffixes(paths):
    """Return the shortest component-wise suffix distinguishing each path."""
    paths = [str(path) for path in paths]
    parts = {path: Path(path).parts for path in paths}
    result = {}
    for path in paths:
        own = parts[path]
        for count in range(1, len(own) + 1):
            suffix = own[-count:]
            if all(other == path or parts[other][-count:] != suffix for other in paths):
                break
        result[path] = str(Path(*suffix))
    return result


@dataclass
class DataAsset:
    """A physical file retained by the project."""

    asset_id: str
    path: str
    source: LoadedSource
    sample_id: str
    original_path: str | None = None

    @property
    def is_available(self) -> bool:
        return self.source.is_open


@dataclass
class Channel:
    """A named channel, optionally backed by data in a sample."""

    key: str
    name: str
    ref: ElementRef | None = None
    settings: Any = None
    data_source: Any = None

    def __post_init__(self):
        if not self.key:
            raise ValueError("Channel key must not be empty")

    @property
    def is_available(self) -> bool:
        if self.data_source is None:
            return False
        source = getattr(self.data_source, "source", None)
        return source.is_open if source is not None else self.data_source.is_available


@dataclass
class ChannelOverride:
    """Sample-local changes to an inherited or local channel."""

    name: str | None = None
    settings: Any = None


class SampleChannelState(Enum):
    """How a sample uses one of its available channels."""

    SKIP = "skip"
    INHERIT = "inherit"
    OVERRIDE = "override"


@dataclass(frozen=True)
class ResolvedChannel:
    """The effective channel presented for one sample."""

    key: str
    name: str
    ref: ElementRef
    settings: Any
    overridden: bool
    available: bool


@dataclass(frozen=True)
class LayerPresentation:
    """Saved presentation of one segmentation viewer layer."""

    visible: bool
    opacity: float
    blending: str
    color: tuple[float, float, float, float] | None = None
    label_mode: str | None = None
    palette_index: int | None = None
    gain: float | None = None


@dataclass
class SegmentationLayerSettings:
    """Saved layer order and presentation for one segmentation result."""

    order: tuple[str, ...] = ()
    layers: dict[str, LayerPresentation] = field(default_factory=dict)


@dataclass
class SegmentationPreview:
    """Inspection layers selected before a sample/method has a completed run."""

    input_ref: ElementRef | None = None
    reference_refs: tuple[ElementRef, ...] = ()
    layer_settings: SegmentationLayerSettings = field(default_factory=SegmentationLayerSettings)


@dataclass
class SegmentationResult:
    """The most recent successful run of one method for one sample."""

    sample_id: str
    method_id: str
    input_ref: ElementRef
    parameters: SegmentationParameters
    output: SegmentationOutput
    layer_settings: SegmentationLayerSettings = field(default_factory=SegmentationLayerSettings)
    postprocessing: SegmentationPostprocessing = field(default_factory=SegmentationPostprocessing)
    reference_refs: tuple[ElementRef, ...] = ()
    _processed_cache: Any = field(default=None, init=False, repr=False, compare=False)
    _resized_cache: Any = field(default=None, init=False, repr=False, compare=False)

    @property
    def resized_labels(self):
        """Cache expansion/shrinking independently of the subsequent area cutoff."""
        key = (self.output, self.postprocessing.expansion)
        if self._resized_cache is None or self._resized_cache[0] != key:
            labels = (
                resize_segments(self.output.labels, self.postprocessing.expansion)
                if self.postprocessing.expansion
                else self.output.labels
            )
            self._resized_cache = key, labels, segment_areas(labels)
        return self._resized_cache[1]

    @property
    def unfiltered_segment_areas(self):
        """Areas after resizing, before removing whole undersized instances."""
        _ = self.resized_labels
        return self._resized_cache[2]

    @property
    def processed_labels(self):
        """Cache corrected labels separately from the original method output."""
        key = (self.output, self.postprocessing)
        if self._processed_cache is None or self._processed_cache[0] != key:
            labels = filter_segments(self.resized_labels, self.postprocessing.minimum_area)
            self._processed_cache = key, labels, segment_areas(labels)
        return self._processed_cache[1]

    @property
    def segment_areas(self):
        """Return retained IDs and pixel areas for overview and inspection."""
        _ = self.processed_labels
        return self._processed_cache[2]


@dataclass(frozen=True)
class ClusteringParameters:
    """Method settings independent of segmentation; legacy class counts remain compatible."""

    min_k: int = 3
    max_k: int = 10
    method_options: dict = field(default_factory=dict)


@dataclass
class ClusteringSettings:
    """Project configuration shared across runs; manual cutoffs belong to sample/element pairs."""

    intensity: ClusteringParameters = field(default_factory=ClusteringParameters)
    abundance: dict = field(default_factory=lambda: dict(ABUNDANCE_DEFAULTS))
    abundance_by_method: dict[str, dict] = field(default_factory=dict)
    cutoffs: dict[str, dict[str, float]] = field(default_factory=dict)

    thresholds: dict[str, dict[str, dict[str, float | None]]] = field(default_factory=dict)

    method_cutoffs: dict[str, dict[str, dict[str, float | None]]] = field(default_factory=dict)
    minimum_sizes: dict[str, int] = field(default_factory=dict)

    def reset_method(self, method_id):
        """Reset one method while preserving settings inherited by the other methods."""
        if method_id == DEFAULT_CLUSTERING_METHOD:
            self.intensity = ClusteringParameters()
            return
        # Older projects share manual relative cutoffs. Preserve the other
        # method's effective overrides before discarding this legacy storage.
        for other in ("cutoff-proximity", "tomato"):
            if other == method_id:
                continue
            for sample_id in self.cutoffs:
                values = self.parameters(sample_id, other).method_options["cutoff_scales"]
                target = self.method_cutoffs.setdefault(other, {}).setdefault(sample_id, {})
                for key, value in values.items():
                    target.setdefault(key, value)
        self.cutoffs.clear()
        self.abundance_by_method[method_id] = dict(ABUNDANCE_DEFAULTS)
        self.minimum_sizes.pop(method_id, None)
        self.thresholds.pop(method_id, None)
        self.method_cutoffs.pop(method_id, None)

    def parameters(self, sample_id, method_id):
        """Capture effective options without tying editable settings to computed results."""
        if method_id == DEFAULT_CLUSTERING_METHOD:
            return deepcopy(self.intensity)
        options = deepcopy(self.abundance_by_method.get(method_id, self.abundance))
        options["auto_cutoff"] = True
        if method_id in self.minimum_sizes:
            options["min_cluster_size"] = self.minimum_sizes[method_id]
        if method_id != "tomato":
            options.pop("prominence", None)
        options["cutoff_scales"] = dict(self.cutoffs.get(sample_id, {}))
        thresholds = self.thresholds.get(method_id, {}).get(sample_id, {})
        manual = {key: value for key, value in thresholds.items() if value is not None}
        if manual:
            options["thresholds"] = manual
        for key in thresholds:
            options["cutoff_scales"].pop(key, None)
        for key, value in self.method_cutoffs.get(method_id, {}).get(sample_id, {}).items():
            options.get("thresholds", {}).pop(key, None)
            if value is None:
                options["cutoff_scales"].pop(key, None)
            else:
                options["cutoff_scales"][key] = value
        return ClusteringParameters(method_options=options)


@dataclass
class ClusteringResult:
    """The latest successful clustering for one sample and method."""

    sample_id: str
    element_refs: tuple[ElementRef, ...]
    parameters: ClusteringParameters
    xrf_sample: Any
    layer_settings: SegmentationLayerSettings = field(default_factory=SegmentationLayerSettings)
    method_id: str = DEFAULT_CLUSTERING_METHOD
    sidecar: str | None = None

    def __post_init__(self):
        if (
            not isinstance(self.method_id, str)
            or not self.method_id
            or Path(self.method_id).name != self.method_id
            or self.method_id in (".", "..")
        ):
            raise ValueError("Invalid clustering method identity")


@dataclass
class Sample:
    """A group of compatible channel maps used together."""

    sample_id: str
    name: str
    asset_ids: list[str] = field(default_factory=list)
    channels: dict[str, Channel] = field(default_factory=dict)
    # Missing key: inherit a project channel. None: explicitly skip it.
    channel_overrides: dict[str, ChannelOverride | None] = field(default_factory=dict)
    shape: tuple[int, int] | None = None

    @staticmethod
    def _channel_shape(channel: Channel) -> tuple[int, int]:
        if channel.data_source is None:
            raise ValueError(f"Channel {channel.key!r} has no data")
        shape = tuple(channel.data_source.shape)
        if len(shape) != 2 or not all(shape):
            raise ValueError(f"Channel {channel.key!r} must be a nonempty 2-D map")
        return shape

    def replace_asset_channels(self, asset_id: str, channels: list[Channel]) -> None:
        """Atomically add or replace all channels supplied by one asset."""
        remaining = {
            key: channel
            for key, channel in self.channels.items()
            if channel.ref is None or channel.ref.source_id != asset_id
        }
        expected_shape = None
        if remaining:
            expected_shape = self._channel_shape(next(iter(remaining.values())))
        additions = {}
        for channel in channels:
            if channel.key in remaining or channel.key in additions:
                raise DuplicateChannelError(self.name, channel.key)
            shape = self._channel_shape(channel)
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                raise ValueError(
                    f"Channel {channel.key!r} has shape {shape}; sample "
                    f"{self.name!r} uses {expected_shape}"
                )
            additions[channel.key] = channel
        self.channels = remaining | additions
        self.shape = expected_shape

    def remove_asset_channels(self, asset_id: str) -> list[Channel]:
        """Remove and return channels backed by one asset."""
        removed = [
            channel
            for channel in self.channels.values()
            if channel.ref is not None and channel.ref.source_id == asset_id
        ]
        self.channels = {
            key: channel for key, channel in self.channels.items() if channel not in removed
        }
        self.asset_ids = [value for value in self.asset_ids if value != asset_id]
        self.shape = (
            self._channel_shape(next(iter(self.channels.values()))) if self.channels else None
        )
        return removed

    def rename_channel(self, old_key: str, new_key: str, name: str | None = None) -> None:
        if old_key not in self.channels:
            raise KeyError(old_key)
        if new_key != old_key and new_key in self.channels:
            raise ValueError(f"Channel {new_key!r} already exists")
        channel = self.channels.pop(old_key)
        channel.key = new_key
        if name is not None:
            channel.name = name
        self.channels[new_key] = channel
        if old_key in self.channel_overrides:
            self.channel_overrides[new_key] = self.channel_overrides.pop(old_key)

    def effective_channels(
        self, project_channels: dict[str, Channel]
    ) -> dict[str, ResolvedChannel]:
        """Resolve project selection and this sample's differences."""
        effective = {}
        keys = project_channels.keys() | self.channel_overrides.keys()
        for key in keys:
            local_channel = self.channels.get(key)
            if local_channel is None or local_channel.ref is None:
                continue

            if key in self.channel_overrides:
                override = self.channel_overrides[key]
                if override is None:
                    continue
                overridden = True
            else:
                override = None
                overridden = False

            project_channel = project_channels.get(key)
            if project_channel is None and not overridden:
                continue

            default_name = (
                project_channel.name if project_channel is not None else local_channel.name
            )
            default_settings = (
                local_channel.settings
                if local_channel.settings is not None
                else (project_channel.settings if project_channel is not None else None)
            )
            effective[key] = ResolvedChannel(
                key=key,
                name=(
                    override.name
                    if override is not None and override.name is not None
                    else default_name
                ),
                ref=local_channel.ref,
                settings=(
                    override.settings
                    if override is not None and override.settings is not None
                    else default_settings
                ),
                overridden=overridden,
                available=local_channel.is_available,
            )
        return effective


class ProjectData:
    """Own assets, samples, images, shared choices, defaults, and derived results."""

    def __init__(self, element_defaults=None):
        self.element_defaults = (
            ElementSettingsDefaults() if element_defaults is None else element_defaults.copy()
        )
        self.image_defaults = ImageSettings("")
        self.abundance_units = CONCENTRATION_UNITS
        self.assets: dict[str, DataAsset] = {}
        self.samples: dict[str, Sample] = {}
        self.sample_order_custom = False
        self.project_channels: dict[str, Channel] = {}
        self.images: dict[int, ImageSettings] = {}
        self.segmentation_histories: dict[str, SegmentationHistory] = {}
        self.segmentation_edit_sessions: dict[str, SegmentationEditSession] = {}
        self.segmentation_previews: dict[str, dict[str, SegmentationPreview]] = {}
        self.segmentation_method: str | None = None
        self.clustering_results: dict[str, dict[str, ClusteringResult]] = {}
        self.clustering_method = DEFAULT_CLUSTERING_METHOD
        self.analysis_clustering_method = DEFAULT_CLUSTERING_METHOD
        self.clustering_settings = ClusteringSettings()
        self.matrix_plot_settings = {key: MatrixPlotSettings() for key in MATRIX_PLOT_KEYS}
        self.matrix_plot_settings[CLUSTER_DISTANCES] = MatrixPlotSettings(
            palette="viridis", default_palette="viridis"
        )
        self.matrix_publication_settings = MatrixPublicationSettings()
        self.external_data_root: str | None = None

        self.element_settings: dict[ElementRef, Any] = {}

    @property
    def sources(self) -> dict[str, LoadedSource]:
        """Return sources indexed by their stable asset identity."""
        return {asset_id: asset.source for asset_id, asset in self.assets.items()}

    def create_sample(self, name: str, sample_id: str | None = None):
        """Create and register an empty sample with a stable identity."""

        sample_id = sample_id or str(uuid4())
        if sample_id in self.samples:
            raise ValueError(f"Sample {sample_id!r} already exists")
        sample = Sample(sample_id=sample_id, name=name)
        self.samples[sample_id] = sample
        if not self.sample_order_custom:
            self.reorder_samples()
        return sample

    def reorder_samples(self, sample_ids=None):
        """Keep dictionary iteration in alphabetical or explicitly chosen project order."""
        if sample_ids is None:
            sample_ids = sorted(
                self.samples,
                key=lambda sample_id: (self.samples[sample_id].name.casefold(), sample_id),
            )
            custom = False
        else:
            sample_ids = list(sample_ids)
            if len(sample_ids) != len(self.samples) or set(sample_ids) != set(self.samples):
                raise ValueError("Sample order must contain every sample exactly once")
            custom = True
        self.samples = {sample_id: self.samples[sample_id] for sample_id in sample_ids}
        self.sample_order_custom = custom

    @property
    def segmentation_results(self) -> dict[str, dict[str, SegmentationResult]]:
        """Read-only method projection for callers awaiting the candidate chooser."""
        return {
            sample_id: self.segmentation_results_for_sample(sample_id)
            for sample_id in self.segmentation_histories
        }

    def segmentation_result(
        self, sample_id: str | None, method_id: str | None
    ) -> SegmentationResult | None:
        history = self.segmentation_histories.get(sample_id)
        candidate = (
            None if history is None or method_id is None else history.latest_for_method(method_id)
        )
        return None if candidate is None else candidate.result

    def set_segmentation_result(self, result: SegmentationResult) -> SegmentationResult:
        """Register an owned candidate; return its canonical result after deduplication."""
        candidate = self.add_segmentation_candidate(result)
        self.segmentation_previews.get(result.sample_id, {}).pop(result.method_id, None)
        return candidate.result

    def segmentation_results_for_sample(
        self, sample_id: str | None
    ) -> dict[str, SegmentationResult]:
        history = self.segmentation_histories.get(sample_id)
        if history is None:
            return {}
        methods = {
            run.method_id
            for candidate in history.candidates.values()
            for run in candidate.provenance
        }
        return {method: history.latest_for_method(method).result for method in methods}

    def add_segmentation_candidate(self, result: SegmentationResult) -> SegmentationCandidate:
        """Publish to sample history independently of method."""
        if result.sample_id not in self.samples:
            raise KeyError(result.sample_id)
        history = self.segmentation_histories.setdefault(
            result.sample_id, SegmentationHistory(result.sample_id)
        )
        return history.add_result(result)

    def clustering_result(self, sample_id, method_id=None):
        """Get the sample's result for an explicit or currently selected method."""
        return self.clustering_results.get(sample_id, {}).get(method_id or self.clustering_method)

    def set_clustering_result(self, result: ClusteringResult):
        """Replace only this sample/method pair after successful persistence."""
        if result.sample_id not in self.samples:
            raise KeyError(result.sample_id)
        self.clustering_results.setdefault(result.sample_id, {})[result.method_id] = result

    def create_empty_segmentation(self, sample_id, input_ref, shape) -> SegmentationCandidate:
        """Start manual annotation on a sample map, without running an inference method."""
        sample = self.samples[sample_id]
        if input_ref not in {channel.ref for channel in sample.channels.values()}:
            raise ValueError("The input map does not belong to this sample")
        history = self.segmentation_histories.get(sample_id)
        if history is not None and (existing := history.empty_mask(input_ref)) is not None:
            return existing
        result = SegmentationResult(
            sample_id,
            "manual",
            input_ref,
            SegmentationParameters(),
            SegmentationOutput(np.zeros(shape, dtype=np.uint32), "manual", "1"),
        )
        candidate = SegmentationCandidate.from_result(result)
        candidate.name = "Manual mask"
        candidate.name_is_custom = True
        candidate.edited = True
        history = self.segmentation_histories.setdefault(sample_id, SegmentationHistory(sample_id))
        return history.add_candidate(candidate, deduplicate=False)

    def segmentation_reference(
        self, sample_id: str, candidate_id: str | None = None
    ) -> SegmentationReference:
        """Capture an accepted input; omitting candidate_id explicitly uses the active mask.

        Unaccepted editing drafts are not downstream inputs. Consumers keep the
        returned reference with their output instead of looking up the newest run.
        """
        history = self.segmentation_histories.get(sample_id)
        candidate = (
            None
            if history is None
            else history.candidates.get(history.active_id if candidate_id is None else candidate_id)
        )
        if candidate is None:
            raise ValueError("The requested segmentation mask is unavailable")
        return SegmentationReference.from_candidate(candidate)

    def segmentation_reference_is_current(
        self, reference: SegmentationReference, candidate_id: str
    ) -> bool:
        """Compare with a consumer's chosen input, independently of the viewer selection.

        A missing input is outdated. The caller supplies its intended candidate,
        which may differ from the mask currently being inspected in the viewer.
        This check neither updates results nor recomputes labels.
        """
        history = self.segmentation_histories.get(reference.sample_id)
        candidate = None if history is None else history.candidates.get(candidate_id)
        return reference.matches(candidate)

    def resolve_segmentation_reference(self, reference: SegmentationReference):
        """Return the recorded read-only labels, or report an unavailable exact revision."""
        history = self.segmentation_histories.get(reference.sample_id)
        candidate = None if history is None else history.candidates.get(reference.candidate_id)
        return reference.labels(candidate)

    def rename_sample(self, sample_id: str, name: str) -> None:
        if not name:
            raise ValueError("Sample name must not be empty")
        self.samples[sample_id].name = name
        if not self.sample_order_custom:
            self.reorder_samples()

    def add_project_channel(self, key: str, name: str | None = None, settings=None) -> Channel:
        """Add a channel to the selection inherited by samples."""
        if not key:
            raise ValueError("Channel key must not be empty")
        channel = self.project_channels.get(key)
        if channel is None:
            channel = Channel(key=key, name=name or key, settings=settings)
            self.project_channels[key] = channel
        else:
            if name is not None:
                channel.name = name
            if settings is not None:
                channel.settings = settings
        return channel

    def add_project_channel_from_sample(self, sample_id: str, key: str) -> Channel:
        local = self.samples[sample_id].channels[key]
        return self.add_project_channel(key, name=local.name, settings=local.settings)

    def remove_project_channel(self, key: str) -> None:
        """Remove a project default without deleting local overrides."""
        self.project_channels.pop(key, None)

    def rename_project_channel(self, key: str, name: str) -> None:
        if not name:
            raise ValueError("Channel name must not be empty")
        self.project_channels[key].name = name

    def sample_channel_state(self, sample_id: str, key: str) -> SampleChannelState:
        """Return whether a sample skips, inherits, or overrides a channel."""

        sample = self.samples[sample_id]
        if key in sample.channel_overrides:
            return (
                SampleChannelState.SKIP
                if sample.channel_overrides[key] is None
                else SampleChannelState.OVERRIDE
            )
        if key in self.project_channels:
            return SampleChannelState.INHERIT
        return SampleChannelState.SKIP

    def inherit_sample_channel(self, sample_id: str, key: str) -> None:
        sample = self.samples[sample_id]
        if key not in sample.channels:
            raise KeyError(key)
        if key not in self.project_channels:
            raise KeyError(f"No project channel {key!r} to inherit")
        sample.channel_overrides.pop(key, None)

    def skip_sample_channel(self, sample_id: str, key: str) -> None:
        sample = self.samples[sample_id]
        if key not in sample.channels:
            raise KeyError(key)
        sample.channel_overrides[key] = None

    def override_sample_channel(
        self, sample_id: str, key: str, *, name: str | None = None, settings=None
    ) -> ChannelOverride:
        """Select a local-only channel or override an inherited one."""
        sample = self.samples[sample_id]
        local = sample.channels[key]
        override = ChannelOverride(
            name=local.name if name is None else name,
            settings=local.settings if settings is None else settings,
        )
        sample.channel_overrides[key] = override
        return override

    def revert_sample_channel(self, sample_id: str, key: str) -> None:
        """Remove a local decision, inheriting when the project has the key."""
        self.samples[sample_id].channel_overrides.pop(key, None)

    def edit_channel(
        self,
        sample_id: str,
        key: str,
        *,
        name=None,
        settings=None,
        project_scope: bool | None = None,
    ) -> None:
        """Edit project scope for one sample, local scope for several."""
        sample = self.samples[sample_id]
        local = sample.channels[key]
        if project_scope is None:
            populated = sum(bool(item.channels) for item in self.samples.values())
            project_scope = populated <= 1
        if project_scope:
            project_channel = self.project_channels.get(key)
            if project_channel is None:
                project_channel = self.add_project_channel_from_sample(sample_id, key)
            if name is not None:
                project_channel.name = name
            if settings is not None:
                project_channel.settings = settings
            sample.channel_overrides.pop(key, None)
        else:
            current = sample.channel_overrides.get(key)
            if not isinstance(current, ChannelOverride):
                current = ChannelOverride(
                    name=(
                        self.project_channels[key].name
                        if key in self.project_channels
                        else local.name
                    ),
                    settings=local.settings,
                )
            if name is not None:
                current.name = name
            if settings is not None:
                current.settings = settings
            sample.channel_overrides[key] = current

    @staticmethod
    def _tiff_file_prefix(used_keys):
        """Choose the first letter prefix not used by another channel key."""
        index = 0
        while True:
            value = index
            letters = ""
            while True:
                value, remainder = divmod(value, 26)
                letters = chr(ord("A") + remainder) + letters
                if value == 0:
                    break
                value -= 1
            if not any(key == letters or key.startswith(f"{letters}-") for key in used_keys):
                return letters
            index += 1

    def _source_channels(self, source, channel_names=None, used_keys=()):
        """Build channels using saved names, source names, or TIFF name suggestions."""
        candidates = source.list_elements()
        names = channel_names or {}
        proposal = infer_tiff_import(source.filename) if source.kind == "tiff" else None
        tiff_prefix = (
            self._tiff_file_prefix(used_keys)
            if proposal is not None and len(candidates) > 1
            else None
        )
        channels = []
        for index, candidate in enumerate(candidates):
            if candidate.ref.item_id in names:
                key, name = names[candidate.ref.item_id]
            elif candidate.key is not None:
                key = name = candidate.key
            elif proposal is not None:
                if tiff_prefix is None:
                    key = proposal.channel_key
                    name = proposal.channel_name
                else:
                    component_name = (
                        candidate.name
                        if candidate.name in {"Red", "Green", "Blue", "Alpha"}
                        else str(index + 1)
                    )
                    key = name = f"{tiff_prefix}-{component_name}"
            else:
                key = name = candidate.name
            channels.append(
                Channel(
                    key=key,
                    name=name,
                    ref=candidate.ref,
                    settings=self.element_settings.get(candidate.ref),
                    data_source=source.channel_data(candidate.ref),
                )
            )
        return channels

    def register_source(
        self, source: LoadedSource, *, sample_id=None, channel_names=None
    ) -> Sample:
        """Register a source, optionally adding it to an existing sample.

        Validate all maps before changing the sample. An existing asset keeps
        its sample and source identity when its backing file is reopened.
        """
        source_id = source.source_id
        existing_asset = self.assets.get(source_id)
        if existing_asset is not None:
            sample = self.samples[existing_asset.sample_id]
        elif sample_id is not None:
            sample = self.samples[sample_id]
        else:
            name = (
                infer_tiff_import(source.filename).sample_name
                if source.kind == "tiff"
                else source.alias
            )
            sample = Sample(str(uuid4()), name)

        channels = self._source_channels(source, channel_names, sample.channels)
        if source.kind == "tiff":
            for channel in channels:
                channel.data_source.array()
        sample.replace_asset_channels(source_id, channels)

        if sample.sample_id not in self.samples:
            self.samples[sample.sample_id] = sample
            if not self.sample_order_custom:
                self.reorder_samples()
        if source_id not in sample.asset_ids:
            sample.asset_ids.append(source_id)
        self.assets[source_id] = DataAsset(
            asset_id=source_id,
            path=source.filename,
            source=source,
            sample_id=sample.sample_id,
            original_path=source.filename,
        )
        self.update_external_data_root()
        return sample

    def register_unavailable_source(
        self,
        source: LoadedSource,
        *,
        sample_id: str,
        channels,
        shape,
        original_path=None,
    ) -> Sample:
        """Restore a closed source and its channel identities from project metadata."""
        sample = self.samples[sample_id]
        restored = []
        for channel_obj in channels:
            ref = ElementRef(source.source_id, channel_obj["item_id"])
            restored.append(
                Channel(
                    key=channel_obj["key"],
                    name=channel_obj["name"],
                    ref=ref,
                    data_source=source.channel_data(ref),
                )
            )
        existing_keys = set(sample.channels)
        if existing_keys & {channel.key for channel in restored}:
            raise ValueError(f"Sample {sample.name!r} contains duplicate channel keys")
        sample.channels.update({channel.key: channel for channel in restored})
        sample.shape = tuple(shape) if shape is not None else sample.shape
        sample.asset_ids.append(source.source_id)
        self.assets[source.source_id] = DataAsset(
            asset_id=source.source_id,
            path=source.filename,
            source=source,
            sample_id=sample_id,
            original_path=original_path or source.filename,
        )
        return sample

    def update_external_data_root(self, project_dir=None) -> str | None:
        """Record the common parent of data outside the project directory."""
        project_path = Path(project_dir).resolve() if project_dir is not None else None
        external = []
        for asset in self.assets.values():
            path = Path(asset.path).resolve()
            if project_path is None or not path.is_relative_to(project_path):
                external.append(str(path.parent))
        self.external_data_root = None
        if external:
            try:
                common = Path(os.path.commonpath(external))
            except ValueError:
                # Windows paths on different drives have no common root.
                pass
            else:
                if common != Path(common.anchor):
                    self.external_data_root = str(common)
        return self.external_data_root

    def replace_asset_path(self, asset_id: str, path: str) -> None:
        """Reopen an asset elsewhere without changing any stable references.

        Check kind, item IDs, and map shapes before transferring the new file
        handle to the existing source. A failed validation leaves it intact.
        """
        from .source_refs import open_source

        asset = self.assets[asset_id]
        replacement = open_source(path)
        try:
            if replacement.kind != asset.source.kind:
                raise ValueError(f"Replacement is {replacement.kind}, expected {asset.source.kind}")
            old_items = {
                channel.ref.item_id
                for channel in self.samples[asset.sample_id].channels.values()
                if channel.ref is not None and channel.ref.source_id == asset_id
            }
            new_items = {candidate.ref.item_id for candidate in replacement.list_elements()}
            if new_items != old_items:
                raise ValueError("Replacement does not contain the same maps")
            expected_shape = self.samples[asset.sample_id].shape
            for item_id in new_items:
                ref = ElementRef(replacement.source_id, item_id)
                if tuple(replacement.channel_data(ref).shape) != expected_shape:
                    raise ValueError("Replacement maps do not have the sample shape")

            source = asset.source
            alias = source.alias
            source.close()
            source.filename = replacement.filename
            source.alias = alias
            source.kind = replacement.kind
            source.handle = replacement.handle
            source.root = replacement.root
            replacement.handle = None
            replacement.root = None
            asset.path = source.filename
        finally:
            replacement.close()

    def replace_external_data_root(self, path: str) -> dict[str, str]:
        """Relocate files using their paths beneath the remembered external root."""
        if self.external_data_root is None:
            raise ValueError("The project has no common external data directory")
        old_root = Path(self.external_data_root)
        new_root = Path(path).resolve()
        failures = {}
        for asset in self.assets.values():
            try:
                relative = Path(asset.path).resolve().relative_to(old_root)
            except ValueError:
                continue
            candidate = new_root / relative
            try:
                self.replace_asset_path(asset.asset_id, str(candidate))
            except Exception as exc:
                failures[asset.asset_id] = str(exc)
        if not failures:
            self.external_data_root = str(new_root)
        return failures

    def rename_single_channel_tiff(self, asset_id: str, new_key: str) -> str:
        """Rename the channel supplied by a single-channel TIFF asset."""
        if not new_key:
            raise ValueError("Channel key must not be empty")
        asset = self.assets[asset_id]
        if asset.source.kind != "tiff":
            raise ValueError("Only TIFF channel keys can be edited")
        sample = self.samples[asset.sample_id]
        channels = [
            channel
            for channel in sample.channels.values()
            if channel.ref is not None and channel.ref.source_id == asset_id
        ]
        if len(channels) != 1:
            raise ValueError("Only single-channel TIFF keys can be edited")
        old_key = channels[0].key
        sample.rename_channel(old_key, new_key, name=new_key)
        if old_key in self.project_channels and not any(
            old_key in candidate.channels for candidate in self.samples.values()
        ):
            previous = self.project_channels.pop(old_key)
            if new_key not in self.project_channels:
                previous.key = new_key
                if previous.name == old_key:
                    previous.name = new_key
                self.project_channels[new_key] = previous
        return old_key

    def remove_asset(self, asset_id: str) -> list[Channel]:
        """Intentionally remove a file and its channels from the project."""
        asset = self.assets[asset_id]
        sample = self.samples[asset.sample_id]
        self.segmentation_histories.pop(sample.sample_id, None)
        self.segmentation_edit_sessions.pop(sample.sample_id, None)
        self.segmentation_previews.pop(sample.sample_id, None)
        self.clustering_results.pop(sample.sample_id, None)
        removed = sample.remove_asset_channels(asset_id)
        asset.source.close()
        self.assets.pop(asset_id)
        for channel in removed:
            if channel.ref is not None:
                self.element_settings.pop(channel.ref, None)
        available_keys = {key for candidate in self.samples.values() for key in candidate.channels}
        for key in list(self.project_channels):
            if key not in available_keys:
                self.project_channels.pop(key)
        self.update_external_data_root()
        return removed

    def remove_sample(self, sample_id: str) -> list[Channel]:
        """Intentionally remove a sample and all files assigned to it."""
        sample = self.samples[sample_id]
        removed = []
        for asset_id in list(sample.asset_ids):
            removed.extend(self.remove_asset(asset_id))
        self.segmentation_histories.pop(sample_id, None)
        self.segmentation_edit_sessions.pop(sample_id, None)
        self.segmentation_previews.pop(sample_id, None)
        self.clustering_results.pop(sample_id, None)
        self.clustering_settings.cutoffs.pop(sample_id, None)
        for thresholds in self.clustering_settings.thresholds.values():
            thresholds.pop(sample_id, None)
        for cutoffs in self.clustering_settings.method_cutoffs.values():
            cutoffs.pop(sample_id, None)
        self.samples.pop(sample_id, None)
        return removed

    def set_element_settings(self, ref: ElementRef, settings: Any) -> None:
        """Store materialized settings and attach them to their channel."""
        self.element_settings[ref] = settings
        for sample in self.samples.values():
            for channel in sample.channels.values():
                if channel.ref == ref:
                    channel.settings = settings

    def channel_for_ref(self, ref: ElementRef):
        """Return ``(sample, channel)`` for a physical channel ref."""
        asset = self.assets.get(ref.source_id)
        if asset is None:
            raise KeyError(ref)
        sample = self.samples[asset.sample_id]
        for channel in sample.channels.values():
            if channel.ref == ref:
                return sample, channel
        raise KeyError(ref)

    def effective_refs(self) -> set[ElementRef]:
        refs = set()
        for sample in self.samples.values():
            refs.update(
                channel.ref for channel in sample.effective_channels(self.project_channels).values()
            )
        return refs

    def clear(self) -> None:
        """Clear all project-owned sample state without replacing containers."""
        self.assets.clear()
        self.samples.clear()
        self.sample_order_custom = False
        self.project_channels.clear()
        self.images.clear()
        self.segmentation_histories.clear()
        self.segmentation_edit_sessions.clear()
        self.segmentation_previews.clear()
        self.segmentation_method = None
        self.clustering_results.clear()
        self.clustering_method = DEFAULT_CLUSTERING_METHOD
        self.analysis_clustering_method = DEFAULT_CLUSTERING_METHOD
        self.clustering_settings = ClusteringSettings()
        for settings in self.matrix_plot_settings.values():
            settings.reset()
        self.matrix_publication_settings.reset()
        self.element_settings.clear()
        self.external_data_root = None
