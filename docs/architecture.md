# Exhale architecture

This document describes the durable structure of Exhale. The file-by-file
index is in [`code-overview.md`](code-overview.md), while enforceable coding
and documentation conventions are in [`development.md`](development.md).

## Application structure

Exhale is a Qt desktop application for organizing X-ray fluorescence maps,
configuring their presentation, composing publication images, and running
cell-segmentation and clustering analysis. `exhale.__main__` creates the Qt
application and `MainWindow`; `MainWindow` owns the application shell and
wires the feature-specific objects together.

`rendering` reads the global software-rendering preference before `QApplication`
and OpenGL initialization. If the embedded viewer fails, `MainWindow` presents
the original error and requires a choice to quit, continue with segmentation and
clustering disabled for this session, or save software rendering and restart.
Supporting native launchers perform the restart after the child exits; source
and uv runs relaunch directly. Older native launchers require a manual restart.
A degraded session retains a visible error-details control.

Qt is accessed through `qtpy`. Layouts are authored in Qt Designer `.ui`
files. The corresponding `*_ui.py` modules are generated build products and
contain no application policy.

`EditController` routes main-window Edit actions by focus. Native editors keep
their own key handling. Result tables share `ResultTableView` so selection
copying also works in dialogs. Matrix copying uses the same whole-table
operation as the plot's copy button.

`AppearanceManager` owns application color-scheme selection and palette changes.
On Windows with Qt 6.8+, the native scheme override and matching platform palette
are applied together, including native controls and accent colors. Older Qt uses
Fusion for explicit light/dark choices. System selection clears application
palette overrides and follows platform changes. Custom palette resources are
refreshed through the manager's change signal.

On Windows 11, Light selects Qt's native Win32/UXTheme style (`windowsvista`),
with its complete platform light palette. Dark retains the Windows 11 style;
System follows the OS scheme. Qt performs real style changes so frame and layout
caches update together. Platform-specific decisions stay in `appearance`.
`ItemTreeWidget` gives flat lists and hierarchical views the same native tree/item
construction. Qt owns row spacing, indentation and selection markers; shared
interaction delegates supply element-state glyphs at native indicator sizes.
Splitters retain the inherited background and share a palette-aware grip on
all styles.
Data color swatches paint their actual color independently of themed button fills.

`UpdateController` owns desktop release-check scheduling, its worker and update
confirmation. Application preferences store the daily-check setting and last
attempt. `updates` identifies the running uv tool using its environment path and
receipt, checks PyPI, and provides a copied standard-library helper outside the
environment being updated. A pipe delays mutation until the application process
exits. Shared application locks and an exclusive helper lock prevent replacement
while another recognised Exhale instance is running. uv retains the original
extras and constraints; this workflow does not rewrite dependency selections.
For native Windows/macOS installations, the parent launcher supplies a runtime
identity and a token for the launched application. Exhale writes a request when
quitting; the parent consumes it after process exit while retaining its runtime
lock. The parent stages a fresh environment with the selected backends, checks
its version and launcher requirements using metadata, publishes it atomically, and reopens Exhale with a saved
result. Failed preparation retains the working environment. The installed record's
`wheel` identifies the installer baseline; `version` records an application update
without making the existing launcher demand its bundled application again.
The local update trial uses a loopback-only release-check override and a local
package index, with isolated uv tools and application preferences, to exercise
that workflow without publishing test releases.

Large workflows should have a coherent owner rather than accumulating in the
window. `ProjectTab` coordinates project and sample controls,
`ProjectManager` owns project-directory operations, `SourceManager` owns
source-file import, closure, removal, and relocation, and `ProjectStateManager`
owns dirty-state, autosave, and recovery policy.
Dropping local files on the Project data sample tree invokes the same
project-level source import as Add files to project. `ProjectTab` accepts copy
drops; `SourceManager` retains file validation, duplicate handling, TIFF grouping,
and dependent UI refreshes.
`AnalysisController` owns Segmentation-tab selection, execution, result
display, and export, including its worker and Napari state.
`CorrelationController` owns the independent Relationships subtabs, their
disposable numerical results, session caching, and result presentation.
`ElementController` owns Element maps selection, effective channel
presentation, transformation controls, and single-map display.
`ImageController` owns composed-image selection, slot and override editing,
presentation controls, canvas mapping, and export. Dialog classes translate
between focused groups of controls and their settings objects. `NapariHelper`,
`ImageCanvas`, `ImageComposer`, and the layer widgets own their respective
visualization concerns.

## Project and channel model

Widget-independent models and source handling live in `exhale.data`. This
package must not import Qt widgets or application controllers.
Matrix palette definitions also live there, so project settings and renderers
use one palette catalog.

`ProjectData` is the authoritative owner of loaded assets, samples,
composed-image settings, project-level channel selection, per-sample channel
overrides, segmentation results, and shared defaults. A `DataAsset` represents
a physical source file; a `Sample` groups compatible channel maps; and a
`Channel` describes one map within that sample.

`ElementRef` is the stable identity of a map: it combines a source identity
with an item identity inside that source. HDF5 dataset paths and TIFF
page/component identifiers remain storage details behind this common value.
Raw filename/dataset tuples must not become a second identity system.
The source identity is initially its absolute path and remains unchanged when
the backing file is relocated; `LoadedSource.filename` records the current path.

`ChannelData` separates access to a two-dimensional map from its storage.
`ArrayChannelData` owns an already-materialized NumPy array, while
`SourceChannelData` reads through an open `LoadedSource` and may retain a
disposable array cache. Closing a source invalidates uncached file-backed data
but does not invalidate arrays which have already been materialized.

`ElementSettings` contains display and normalization settings for a channel.
Project and sample resolution determines the effective settings. An image slot
normally refers to those effective settings; only an explicit image override
owns a copy. `ImageSettings` records the distinction so propagation is not
inferred from object identity alone.
For a sample channel, an absent override inherits the project selection, a
`None` override skips it, and a `ChannelOverride` explicitly selects local
settings. A channel without a project selection is absent unless overridden.

`ElementController` presents and edits those settings without owning a second
model copy. Its current selection and editor context are controller UI state;
they are not mirrored on `MainWindow`.


Sample iteration is alphabetical by default. The Project data tree can move
selected sample groups with drag-and-drop. Custom order is saved as sample IDs
in the sample_order field. New samples append to a custom order. Sort A–Z restores
automatic alphabetical ordering. Sample selectors and batch dialogs follow
the project order. File drops continue to import files independently.


## Source loading and import

`exhale.data.source_refs` detects HDF5 and TIFF files by content, validates
that their maps are nonempty two-dimensional numeric arrays, and owns the
underlying file handles. `exhale.data.tiffimport` makes conservative, editable
sample and channel-name suggestions from TIFF filenames; it does not determine
semantic identity.

All channels in one sample must have compatible shapes. `ProjectData` performs
that validation when an asset is added or replaced and prevents duplicate
channel keys within a sample.

Samples can also own categorical region annotations. Import accepts a
single-page non-negative integer TIFF that matches the sample's pixel grid.
The source manager publishes an immutable project TIFF identified by annotation
ID. The manifest stores that ID and the display name. Label zero is unannotated.
Annotations remain separate from selectable element maps and segmentation masks.

`SourceManager` is the application boundary around those model operations. It
opens and closes file handles, coordinates source removal or relocation, and
refreshes the controllers affected by a successful change. `MainWindow` only
wires source actions to that manager and supplies application-level dialogs.

## Images and visualization

Image composition, display, and image-specific controls live in
`exhale.imaging`.

`ImageComposer` converts selected element maps and their `ImageSettings` into
an exact RGBA canvas. `ComposedImageMapping` maps displayed pixels back to the
merged source coordinates. `ImageCanvas` displays arrays without changing
their numeric meaning and reports interaction coordinates in array space.

`ImageController` owns the current composed-image selection and its disposable
composer and canvas state. Saved `ImageSettings` remain in `ProjectData`; the
selection is not mirrored on `MainWindow`.

Napari is isolated behind `NapariHelper`. `LayerListWidget` and
`LayerRowWidget` expose the presentation state of embedded layers without
becoming an alternative owner of the layer data. Re-entering the Segmentation
tab retains an unchanged result view; changed element transformations replace
only the corresponding image-layer data. Shared initial fitting follows actual
canvas geometry while startup layouts settle, ending on canvas interaction or
leaving the view. Opening a new project resets this first-display fitting.

## Analysis and derived results

Analysis execution, persistence, and result visualization live in
`exhale.analysis`. The remaining element-clustering and legacy region-table implementation in
`xrf_refcopy/` stays behind a separate boundary. Its former neural inference and
combined processing entry points have been removed.

Batch segmentation uses a separate `SegmentationBatchController` owned by
`AnalysisController`. The review dialog captures checked samples and their nuclei
channels; method/options are snapshotted when starting the batch. Both batch
dialogs share All/None/Unprocessed selection actions. Only explicit check states
determine inclusion; existing results are reported but never silently skipped.
The queue is session-only.
One `BatchSegmentationWorker` loads and segments maps sequentially in a background
thread and publishes each completed output through GUI-thread callbacks. Model
acquisition and loaded model caches are reused. Individual failures are collected
while other samples continue; a shared model-acquisition failure stops the queue.

`publish_segmentation(..., activate=False)` saves an immutable candidate while
retaining the sample's current active mask. Working edits and viewer selection
are preserved; first results can be shown for the already-viewed empty sample.
Batch inference locks run/method/options controls while leaving inspection and
editing available. Stop cooperatively cancels current inference and the remaining
queue, keeping published masks. Clearing or closing a project invalidates queued
callbacks and waits for cancellation before source handles are closed. Current
backend calls may finish before cancellation takes effect. Element clustering
cannot run concurrently with either single or batch segmentation.

The lightweight segmentation-method registry supplies stable method IDs,
dependency checks and worker factories without importing numerical backends.
`AnalysisWorker` accepts a private snapshot of one map and returns a
`SegmentationOutput`: validated uint32 instance labels and model identity/version.
It never constructs an `XRFSample`, computes tissue masks, filters instances by
intensity or generates membranes. StarDist calls our direct adapter, preserving
its `predict_instances()` labels; Cellpose uses its own instance reconstruction
with training-matched 0–100 percentile normalization. Upper-percentile clipping
is an internal method parameter. There is no spatial resampling.

`segmentation_backends` initializes PyTorch and Triton before TensorFlow and
requests TensorFlow GPU memory growth, only when segmentation is first run.
This avoids the tested native LLVM/CUDA loading-order conflicts. Model caching
avoids repeated loading; provenance hashes include the trained weights and, for
StarDist, its architecture and inference thresholds.

`SegmentationResult` associates the output with one input reference, sample,
method, parameter snapshot and layer settings. Segmentation sidecars contain only
labels and model provenance; project JSON contains the reference and run settings.
The sidecar retains the original method output. Project-owned post-processing
settings derive a cached label image without renumbering surviving instances;
display, inspection and statistics use that processed image. Mask export uses
the selected candidate or working edits before post-processing.
Changing the minimum pixel area invalidates the derived cache but does not rewrite
the sidecar. Cached areas and labels are omitted from project state.
Optional reference-map selections and presentation are saved per sample/method.
Before a first successful run, `SegmentationPreview` retains inspection state;
successful output takes over that state and removes the preview entry.
Structurally usable existing nested label datasets load directly without
constructing the legacy model. A failed write leaves the previous sidecar intact;
failed or cancelled workers never replace the project's successful result.

Downstream mask inputs use immutable `data.segmentationref.SegmentationReference`
records containing sample, candidate, revision and post-processing settings.
`ProjectData.segmentation_reference()` captures an accepted candidate; draft edits
are not downstream inputs. Consumers persist `reference.to_json()` with their
own output and reconstruct it with `SegmentationReference.from_json()`.
`segmentation_reference_is_current(reference, candidate_id)` compares with the
consumer's explicitly chosen input. Changed label identity or processing, and
missing inputs, make results outdated. Status is derived, so restoring the exact
input makes results current again. Names, colors, review state, added provenance
and viewer selection do not invalidate numerical results. No check automatically
replaces or recomputes consumer output.

`resolve_segmentation_reference()` returns read-only labels using the recorded
processing settings even if current controls differ. A missing exact revision
raises an unavailable-input error; it never substitutes a newer or active mask.
References do not pin candidates in history; removal or pruning can make an input
unavailable. Future consumers must decide their retention policy when introduced.
Element clustering and cluster-distance results remain segmentation-independent;
no segmentation reference fields or controls are added to them in this stage.

The sample-level candidate model is defined in `data.segmentationhistory` and
owned by `ProjectData.segmentation_histories`. Each candidate owns a snapshot of
labels and mutable presentation/settings, with candidate/revision IDs, name,
parent ID, creation time, Keep/edit flags and revision-specific review state.
Inference events independently record method, model, input reference, parameters
and run identity/time. Identical partitions reuse a candidate even when label IDs
differ; provenance accumulates without replacing its name, corrections or review.
Five recent unprotected candidates are retained, together with active, kept,
edited and reviewed masks. Ancestors needed by retained candidates are preserved.
Selecting a candidate changes neither candidate ordering nor inference recency.

Candidate history is now the authoritative store and is serialized in project
JSON, including active identity, retention order, run provenance, review and
presentation state. Labels live in immutable sample/candidate/revision sidecars.
Publication writes a complete snapshot before updating history; failure leaves
previous results untouched. Duplicate predictions reuse the existing sidecar.
Project save and autosave ensure missing snapshots are written before committing
JSON. Existing snapshots are checked without rewriting their arrays. Labels and
snapshot identities are verified when loading, with independent failures reported.

Method-based saved results still load structurally into candidates, without
rewriting their old files during loading. Their first subsequent save writes
candidate-addressed snapshots and metadata. The Mask chooser selects the sample's
active candidate independently of Method, which controls the next inference run.
Inference options are restored per sample/method without changing the displayed
mask. Mask names are editable, including literal names matching a method ID.
Keep protects a mask from automatic pruning. The Mask layer chooser
adds another saved mask as a read-only layer without changing the active mask.
Its layer-row remove button ends the comparison; compared masks are retained
while in use. Comparison
presentation is saved separately on that candidate, so changing its visibility,
color, opacity or blending does not alter its active-mask presentation. Switching
masks within a sample preserves the camera. Layer ordering is saved with the
active view. No duplicate comparison layer is drawn for the active candidate.

Each sample has at most one whole-image Reviewed for training revision, selected
independently of its active mask. Reviewing another candidate transfers the status
without changing list order or active selection. Lock and review are independent
markers in the chooser. Unaccepted edits cannot be reviewed; accepted corrections
start unreviewed while the previous reviewed snapshot remains available until the
user transfers review. Review changes update JSON without rewriting labels.

Project → Export training data… exports every reviewed sample, regardless of the
active tab, sample or mask. Each new training directory contains matching
uncompressed images/0001.tif and masks/0001.tif pairs plus manifest.json. Images
retain raw source values/dtype; instance masks retain IDs and exclude reversible
post-processing and working drafts. The manifest records sample/channel/source,
candidate/revision, model/run/parameter provenance and project units/resolution.
Publication is atomic: failed reads/writes leave no partial dataset, and existing
exports are never overwritten. The export does not dirty the project or retain
newly materialized source caches.

Cellpose 3 fine-tuning reads the same pairs directly from one saved project.
It preserves the starting checkpoint's diameter calibration and prepares training
images and flow targets at that scale. The split assigns whole samples before
cropping. Held-out inference compares the starting and trained checkpoints on
the complete original-size maps. The report records split identities, training
loss, both checkpoint hashes and per-sample Cellpose AP50, defined as
TP / (TP + FP + FN) at IoU 0.5. If there are no held-out samples, the trainer
still reloads the new checkpoint and runs inference to verify compatibility.

Project → Train segmentation model opens the CPU Cellpose 3 trainer. The dialog
previews the reviewed sample split and runs model acquisition and training in
the background. Stop checks for cancellation between samples, batches and
inference operations. Successful runs publish a checkpoint and report together
under the project's `models/` directory.
The base checkpoint chooser lists the distributed model and previous runs
in the project, and accepts a local Cellpose 3 checkpoint. Training starts
a fresh optimizer with the selected weights and saves under a new model name.
The Cellpose 3 checkpoint in Segmentation options is a project choice used by
single-sample and batch runs. Paths within the project are stored relative to
the project directory. A missing selected file produces an error. Segmentation
run provenance records the checkpoint hash.

Pruning removes only live history entries. Sidecar files remain available to
older saved-project and recovery JSON, including after a run is discarded.
After successful publication, obsolete label files are removed only when neither
live state nor any readable project/autosave manifest in the directory needs them.
An unreadable manifest prevents cleanup. Downstream references retain old IDs,
not old pixels, and therefore do not keep obsolete label files alive.

`SegmentationEditSession` owns the mutable working copy for a sample's active
candidate. Editing/Post-processing tabs choose between that unprocessed mask and
the derived resized/filtered result. Selection uses thin white outlines with a
dark outer edge, kept at fixed screen width as zoom changes. Outline layers are
read-only, excluded from the layer controls and saved presentation, and never
become label data. Click selects; Ctrl+click toggles additional IDs. Inspection
and summaries read the working labels while Editing is active.

Basic editing uses filled freehand outlines and pixel-snapped round brushes.
Shift+outline adds to the selected instance; Ctrl+outline subtracts. Brush size
is an integer diameter: one pixel paints 1×1 and two pixels paint 2×2. Odd
sizes center on pixels and even sizes on pixel intersections. The transient Qt
brush overlay uses that same rasterizer and tracks the camera in canvas
coordinates. Light/dark shading and outline modifier cursors are viewer-only;
no decoration is added to mask data, Napari layers, saved state or exports. Pointer previews
are disposable; each released stroke commits one atomic command, including any
automatic disconnection split. Other instances are protected by default.
Eight-connected parts keep a surviving ID on the largest part when split;
other parts receive unused uint32 IDs.

The full-sized tool buttons expose viewer-scoped S/O/B/E/Delete shortcuts in
their tooltips. Pending Ask decisions are undoable with their stroke and saved
with drafts. Changing the selected segment resolves its pending questions before
selection moves, with the affected instance outlined. Clicked coordinates are
looked up again after splitting so selection follows the clicked part.
Accept changes publishes the corrected candidate; Reject changes discards the
whole working session. Navigating away from changed edits offers Accept, Reject
or Cancel. Accept also resolves any remaining disconnections; Cancel retains the
working session and current view. Unchanged editing creates no redundant history.


Merge combines selected instances into the largest selected instance's ID,
including intentionally disconnected selections. Split uses a dividing stroke
through one instance. It blocks crossings of the cut while retaining unrelated
diagonal connections, then assigns cut pixels to the nearest resulting part.
The mask area is preserved; the largest part keeps its ID. Explicit splitting
creates separate IDs regardless of the incidental-disconnection setting. A failed
cut makes no changes. Both operations are single undoable commands.

The Segmentation panel separates running a method from Overview, Edit and
Post-processing pages. A Run segmentation group contains inference inputs and
execution controls. Create, Delete and Restore sit beside the mask heading;
Keep sits beside the chooser. Overview holds naming, training-review and export.
Accepting or rejecting edits returns to Overview. Create opens Edit on an empty
mask sized from the selected nuclei map, with manual provenance and no inference.
Manual masks are retained like accepted corrections and use the same immutable
snapshots and training-export path. Create is disabled while a blank mask already
exists for the selected source map.
The selected inference method
belongs to the project. Brush and eraser sizes, feature fitting and its distance,
segment protection and disconnected-parts preferences belong to application
settings; changing them does not dirty the project or remember the active tool.

Delete removes the selected mask without confirmation, after finishing or
cancelling any current edits.
It removes only the selected candidate, retains corrected descendants and their
run provenance, and clears direct parent links to the removed candidate. The
newest retained mask becomes active when necessary. Comparison references to the
removed candidate are dropped. Restore reverses the most recent deletion for
the sample, including surviving child links and comparison presentation, without
replacing a newer training-review assignment. This session-only removal history
is separate from label-edit Undo/Redo. Immutable sidecars stay available to saved
project/autosave JSON. Reruns use the same Accept/Reject/Cancel boundary, and
accepted corrections remain protected if inference later fails.

Editing commands are atomic rectangular before/after patches, with undo/redo
scoped to the current session. Changed sessions are serialized as separate draft
snapshots with immutable revision paths; project save and autosave preserve them
without altering the source candidate. Undo stacks and selection are not saved.
Recovery resumes the draft in Editing. Entering, selecting, and leaving without
label changes creates neither a candidate nor dirty project state. Switching
mask/sample or returning to Post-processing finishes a changed session as a
protected corrected child on the first edit of a prediction. Later acceptances
advance that working mask's revision under the same candidate ID, name and list
position. Manual masks advance in place from their first acceptance, leaving no
blank ancestor. Keep and comparison presentation persist; training review is
cleared. Net-unchanged or merely renumbered labels do not add history. Starting
inference finishes editing first. Older working pixels are not archived; existing
downstream references retain their own exact IDs and become outdated. Resolution
of an unavailable old revision fails rather than substituting current pixels.

The Element clusters tab has a method selector, a sample selector and an element
selector. One minimum cluster size per method applies across the project.
Cluster sample processes the selected sample; Batch processes all samples with
enabled maps. Each result records its execution parameters. Existing clusters
remain visible after settings change and are replaced on a successful run.
Deleting a method clears its results and settings across the project after
confirmation.

Texture + hysteresis is the default. It intersects intensity hysteresis at the
95th and 98th percentiles with relative-contrast texture above the 99th
percentile. The texture calculation compares a Gaussian-smoothed map with its
5-pixel median filter and divides the difference by a local 20-pixel median with
a positive floor; intensity hysteresis itself uses unsmoothed values clipped at
zero. Otsu and Triangle find a threshold on the finite raw intensities. Foreground
components are labelled with 8-connectivity and filtered by pixel count. Texture
seeds also use Tom's 4-connected minimum-size filter. Region measurements use the
raw map. The sidecar stores the labels, measurements and computed thresholds.

The batch worker reads maps and writes results one sample at a time. Within a
sample, up to four CPU threads process independent maps, with results assembled
in input order. Matching parameters and unchanged map references reuse previous
results. A failure leaves the prior sample result intact and the batch continues.
Stop cancels queued work after in-flight calculations reach a cancellation
boundary and keeps samples already saved. A project generation guard rejects
callbacks from cleared projects.

The Clustering panel exposes project-wide settings for the selected method.
Texture and hysteresis uses low, high, and texture percentiles with a
smoothing sigma for the texture calculation. Otsu and Triangle use a
configurable histogram bin count. Each method retains its minimum cluster size.
Results are indexed by sample and method and stored under
`element-clusters/<method>/`. The checkmark button assigns the method used for
analysis across all samples. The first successful result selects its method.
The chooser keeps that checkmark until the user selects another method or
the method loses its last result. In the latter case the first method in
chooser order with results takes over. With no results the checkmark clears.
Loading an older project keeps settings and results for supported methods. Saving the project writes
only the current records and removes recognized retired sidecars from the
project's clustering directory. Cleanup checks Exhale's HDF5 metadata.
Clustering inputs and results are independent of segmentation.

The lightweight clustering viewer uses the common Napari integration with only
the selected map and cluster overlays. It previews transformed maps before a run,
preserves pan/zoom while switching elements, and stores per-element visibility,
cluster palette/mode and opacity. The same `LayerColorEditor` supplies color
controls here and in the full segmentation layer list.

The morphology inspector measures saved labels from the sample and method
displayed in Clustering. A background worker derives area, eccentricity,
solidity and finite mean abundance from each labelled cluster. These tables
are cached for the lifetime of the result in the current project. Selecting a
cluster in the table locates its bounding box on the map. CSV export includes
the sample, method, parameters and original element references.
The same table reports the fractions of each cluster's pixels in nuclei,
perinuclear rings and extracellular space. It uses the reviewed segmentation
and the ring width from Region measurements. The cache and CSV retain the
exact segmentation revision and ring width. Fractions are blank when the
reviewed labels are absent, empty, or on a grid incompatible with the clusters.

`SegmentationViewer` accepts the result and referenced source map directly,
reusing the common Napari layer controls and fixed-layer pool. It displays the
postprocessed instance-label pixels and keeps computed labels read-only. It can
also show the selected input before any result exists. Optional reference layers
use the sample's element-map transformations and never become inference inputs.
One Add layer menu offers element maps, comparison masks, cluster overlays and
sample annotations. Annotations use categorical labels and the common layer
list for presentation.
Saved labels remain viewable when the source map is unavailable; mismatched map
shapes are not overlaid. Its click/hover inspection reads the displayed labels,
independently of tissue or cluster tables. Layer identities preserve per-sample,
per-method colors, opacity, gain, blending and ordering across result switches.
The controller preserves the camera when switching methods for one sample and
fits when changing samples. Editing controls occupy the upper-left pane; the
upper-right pane switches between an overview (counts, area statistics and cumulative
segment counts by area) and clicked-pixel details. Area statistics use pixels,
percent of the full image and squared project length units. An Overview
button restores the summary after inspection.
Expansion/shrinking precedes whole-instance area filtering, preserving surviving
label IDs. Expansion assigns background to the nearest segment without overlap;
shrinking erodes each instance independently, including at shared boundaries and
image edges. The signed distance and area cutoff are saved per sample/method.
The size-distribution plot uses the resized segments before area filtering, with
a vertical minimum-area cutoff marker; the summary uses the filtered result. Physical areas use the next
larger supported length unit squared to keep the displayed values compact.

Trained model metadata in `analysis.model_store` pins a release URL, expected
byte size and SHA-256 checksum independently of application versions. The
segmentation worker resolves missing weights before importing neural backends.
Transfers and first-use checksum checks run in that same cancellable worker,
with throttled progress forwarded to the existing GUI progress bar. Unique
partial files are replaced atomically only after validation; failed or cancelled
acquisition preserves any existing file and the previous segmentation result.
Unchanged verified files are reused offline. Expected acquisition errors are
shown as ordinary user-facing messages rather than internal-error traces.

`model_settings` reads the application-level model directory. Its default is
Exhale/models under the platform's per-user data location, independent of a
project or Git checkout. Changing the preference selects the location for later
runs; no models are downloaded on startup. The same location and acquisition
path are used by source and installed applications.

The Segmentation tab has one input-map selector. Its method options expose only
Cellpose's minimum area, flow threshold and cell-probability threshold. StarDist
currently has no exposed inference options; clipping remains internal to each
method. Mask export beside the mask chooser writes the original or edited uint32
instance-label array as TIFF before reversible post-processing.

Element clusters and Segmentation export the current view through the shared
publication dialog. The image bounds intersect the visible canvas in source
coordinates, including partially visible edge pixels. Napari renders this
rectangle at native resolution, temporarily padding to a canvas size that
is integral in logical and physical pixels. The renderer restores the camera
even on failure. PDF and SVG embed this raster and draw the scale bar and
label as vector paths. PNG uses the requested page size and DPI. Automatic
size starts at one output pixel per source pixel and grows if the scale bar
needs more space. A fixed page preserves the image aspect ratio.

Standalone element maps and the two Napari views share project settings for
dimensions, DPI, export typography, scale-bar position and colours. Each plot
type remembers its own scale-bar visibility. Live overlays use the UI font.
Element maps exports the visible normalized pixels.

Each composition stores its own presentation and a source rectangle in sample
pixels. Zooming and panning change this rectangle for all panels together.
Fit restores the full sample. Project defaults copy presentation only.
Labels and scale bar uses preview pixels, while the export dialog uses points.
Both edit the same font size relative to the drawn figure width, excluding any
page margins.

The publication dialog passes composition exports to ImageComposer. Pillow
uses nearest-neighbour resizing for explicit output dimensions. The scale bar
uses the framed sample width and stays in the selected corner of the merged
panel. PDF and SVG keep native raster panels and vector annotations. Element
maps also offers TIFF and JPEG alongside PNG.

Element correlations use a sample's selected channels. Pearson and Spearman
omit non-finite pixels pairwise, and Spearman uses average ranks for ties.
Split shows Pearson above the diagonal, Spearman below, and a blank diagonal.
Both can compare raw intensities or binary masks from the clustering method
selected for analysis. Pearson and Spearman coincide on binary inputs.
The region can be the full map, the union of the selected elements' clusters,
or the post-processed nuclei of the mask marked as reviewed. The result retains
the exact segmentation reference. Required missing masks and empty regions
clear the result and explain what is missing.

Manders is directed. Each entry is the sum of the row element's positive
abundance inside the column element's clusters divided by its total positive
abundance in the region. Use pixels where both maps are finite. A zero
denominator gives an undefined result. The diagonal is each element's fraction
inside its own clusters. The display and export use a 0–1 scale.
Rank, region-restricted, and mask-based calculations run in a cancellable
worker. The project saves the matrix method and region.

Element scatter saves its own region selection. Opening a pair from a matrix
copies the matrix region. Both views use the same reviewed nuclei or union
of clusters across selected available elements. The scatter plot, trend,
statistics and export use the same finite pairs inside that region.

For the full map, Element scatter offers a one-sided Pearson block-shuffle test of positive
association on the selected pair of full intensity maps. It starts the square
grid at the top left, discards unfilled edge blocks and blocks containing
non-finite pixels in either map, and requires at least four eligible blocks.
The observed and randomized coefficients use the same pixels. The null
permutes whole blocks of the second map 199 times with seed 0. The p-value is
one plus the number of shuffled coefficients at least as large as observed,
divided by 200. This null assumes exchangeable block positions. The user
chooses the block width. The test runs in a cancellable worker.

Between-sample similarities use Pearson matrices and only channel keys selected
and available in every included sample, so every fingerprint has the same
ordered features. Cohort analysis opens from a completed Sample similarities
matrix and uses those same fingerprints. It summarizes each pair of elements
across the selected samples. Group assignments are editable and are saved
by sample ID when the user saves groups, independently of sample names.
The group comparison uses a two-sided Mann–Whitney U test per element pair
and applies Benjamini–Hochberg adjustment across pairs with valid tests.
Each sample contributes one observation. Unassigned samples are omitted
from the comparison, and each group needs two finite observations per pair.
Group means and their difference are descriptive estimates.

The Mantel test compares two samples with complete finite fingerprints.
The null permutes element labels on both axes of one Pearson matrix together,
keeping the other matrix fixed. Results are two-sided and use every permutation
through six elements, or 999 random permutations at seed 0 above that size.
The test assumes exchangeable element labels. Exported cohort tables include
the contributing sample IDs, element keys and group assignments where applicable.

Cluster-distance matrices use the centroids retained
in a sample's segmentation result and the project's XRF resolution to calculate
directed mean nearest-neighbour distances in physical units. These derived
matrices are disposable session state and are not part of the saved project.
Centroid coincidence uses the same directed nearest-centroid search. It reports
the percentage of row-element clusters with at least one column-element centroid
at or within the chosen radius in image pixels. The diagonal and pairs without
centroids are blank. This mode uses a fixed 0–100% colour scale.

Element PCA runs on first activation and after input changes. Changes while
the tab is hidden wait until activation. Edits during calculation invalidate
the old result and queue only the latest inputs.

Element PCA uses the selected sample's element maps or binary masks from the
clustering method selected for analysis. The background worker fits all
components by singular value decomposition. It fits only pixels finite in
every selected map, and leaves the other pixels empty on the score maps.
The default keeps the origin at zero and divides each map by its standard
deviation over the fitted pixels. Centering at the mean and scaling can be
chosen independently. Constant maps use a scale of one. Numerical zero
components are retained and have zero scores on the fitted pixels.

The scree plot shows the fraction of variance for centered data and the fraction
of squared signal about zero for uncentered data. Its logarithmic view omits
zero values while keeping the component numbers. The loadings table gives the
coefficients of the scaled element maps. Component maps report Moran's I
from horizontal and vertical neighbours, omitting pairs containing missing
pixels. The CSV includes all loadings, the preprocessing coefficients and input
identities. The component TIFF preserves the signed scores, including missing
values, and records the relevant preprocessing and loadings. The camera button
exports the full component map from its scores, independent of screen zoom.
PDF and SVG embed the native raster with vector labels and colour scale.
PNG uses the requested DPI. With both dimensions automatic, one source pixel
maps to one output pixel unless the scale needs more space. A single fixed
dimension determines the other. Two fixed dimensions centre the undistorted
figure on the requested page. PCA has its own project plot settings and shares
publication typography and output writers with matrices.

The map uses the same bounded image view as Element maps and shares
right-hand colour scale label placement with the matrix plots.

Scree and element scatter exports use the same publication typography and
file formats. Each has separate project dimensions and DPI. Automatic sizing
starts at 100 mm wide and a 3:2 aspect ratio, expanding to fit the axis labels.
The scree export follows the log scale checkbox. Element scatter exports use
all finite pixel pairs or the
same smoothed log-density grid and levels as the viewer. Density figures use
the light-theme grayscale with an optional left or right scale. PDF and SVG
keep marks and axes as vectors and embed only the density raster.

Region measurements use the selected sample's reviewed segmentation with its
accepted post-processing settings. The result carries the exact segmentation
reference. A perinuclear ring assigns pixels outside the nuclei to the nearest
nucleus within the selected width. Rings stop at the edge of the map and never
overlap. Set the width to zero to measure only nuclei. The table shows area,
finite pixel count and mean element abundance for each nucleus or ring.
Optional cluster measurements use the clustering method selected for analysis.
They count distinct cluster IDs that share pixels with each region and count
only the overlapping pixels. Cluster mean abundance averages the finite
overlapping pixel values. It is undefined when none are finite. One cluster
can contribute to several regions.

An optional imported annotation or exact saved segmentation revision assigns
the largest overlapping positive annotation label to each nucleus and its ring.
Tied labels are left unassigned. The overlap fraction is the largest overlap
divided by the nucleus area, including unannotated pixels. CSV export includes
the annotation identity and, for saved masks, the exact segmentation reference.

Region measurements start automatically when the tab is active. Input changes
clear obsolete results and interrupt the worker. Only the latest request runs
when the worker finishes and the tab is visible.
The project stores measurement options. CSV includes sample and source identities,
the exact segmentation revision and post-processing, ring width, abundance
units, and clustering method and parameters when used.

Cluster-distance null simulations use independent centroid sets per element
within the union of existing segmentation cluster masks. A cancellable Qt worker
operates on private array snapshots. Its complete matrix is cached in pixels,
independently of the displayed minimum cluster count and XRF resolution.
Observed SD describes the spread of distances and can be shown alongside means
in project length units, pixels, or null-model normalized units. Null percentiles count simulated mean distances strictly below
the observation, with no multiple-testing correction. Percentile display uses
the full simulation precision (0.1 percentage points for 1,000 simulations),
a fixed 0–100% scale, and no secondary SD.
Element density views use regular bins spanning all paired finite values and
retain source values as plot coordinates. Bin counts are divided by their
value-space areas and interpolated in value space. The user can set the bin
count or instead show an ordinary scatter plot. A single-worker queue handles
map reads, statistics, density preparation and viewport rasterization. New
requests replace pending work and the controller ignores superseded results.
The point layer accumulates translucent markers for all visible finite pairs.
Zoom and pan reuse the paired arrays. The optional line fits Y on X by ordinary
least squares with an intercept, using the full finite pairs in both modes.
The legend uses the less populated right corner. Exports retain the line,
legend and full data extent regardless of zoom.
Matrix plots share a renderer-independent specification between their
interactive view and a publication renderer for PDF, PNG, and SVG. Text
measurement, cell-size, label-extent, and colour-bar spacing rules are
calculated centrally. Export typography is shared by the project's matrix
plots, while dimensions and appearance belong to each matrix type. PDF and SVG
use vector cells and text; PNG uses the same physical layout at the selected
DPI.

Completed element clustering is represented by one `ClusteringResult` per sample
and method. The stable method ID is saved in both the project entry and sidecar;
map arrays and measurements live in method-specific HDF5 files. Segmentation
masks instead use immutable candidate/revision HDF5 snapshots. The main project
file stores associations, parameters and presentation. Presentation is keyed by
fixed role or source element reference, independently of display-name changes
and pooled Napari layer reuse.

## Persistence and state changes

Saved-project persistence, lifecycle policy, and project controls live in
`exhale.project`. `exhale.project.projectio` is the only module which
translates the live project graph to and from the JSON project representation.
It accepts `ProjectData` rather than a window and does not update widgets or
emit GUI signals. `ProjectManager` performs the coordinated post-load UI
refresh. Paths are stored with relocatable forms where possible. Loading is
structurally tolerant according to the policy in
[`development.md`](development.md), but core project identity and sample/asset
structure remain mandatory.

`ProjectStateManager` compares a canonical serialized snapshot with the last
saved or loaded state. It schedules autosaves, handles recovery data, and
guards project replacement when unsaved work exists. `ProjectManager` handles
directory selection and delegates serialization and dirty-state decisions to
the appropriate modules. `SourceManager` handles the independent lifecycle of
the data files referenced by the project.

Application-wide window state is separate from project data. `QSettings`
stores the window geometry, active tab, and all main-window splitter
layouts. Splitters restore only after their containing tab has usable geometry
and are saved only after they have been initialized. A saved layout containing
a completely collapsed pane is discarded in favor of the default proportions
so application state cannot make a panel effectively disappear on restart.

Static tooltip text is kept in `exhale.tooltips`, independently of Designer
XML and generated modules. The catalogue uses stable Qt object names and is
applied with strict lookup so UI renaming cannot silently drop help text.
Tooltips whose text changes with widget state remain with that behavior.

## Ownership rules

Mutable semantic state has one owner. Widgets display or edit it but must not
maintain independent authoritative copies. File-backed caches, composed
images, histograms, Napari layers, and formatted result tables are derived and
disposable.

Errors caused by user data should identify the affected source or operation
and remain recoverable where the rest of a project is usable. Programming
errors should fail clearly rather than being converted into plausible but
incorrect state.


## Distribution of segmentation libraries

Optional `stardist` and `cellpose` package extras supply the inference frameworks.
The base application imports neither backend eagerly. A
pinned DINOv3 source archive is installed through `requirements-cellpose.txt` for
source/pip installations and private installer-managed environments; public PyPI
metadata contains no direct URL requirement. The native installers install
selected libraries from their normal Python distributions. Only the large trained-model files use on-demand
acquisition. Normal application startup still avoids importing neural backends;
the explicit startup-check mode validates their imports without fetching weights.


## macOS runtime ownership

The Mac distribution uses a native AppKit setup/launcher and a private uv runtime,
separate from ordinary uv tool installations. The read-only app bundle contains
uv, the application wheel, a requirements file and the setup driver.
`packaging/macos/runtime.py` owns environment creation, metadata verification, atomic
activation and removal under the current user's Application Support directory.
`Launcher.swift` owns backend selection and setup feedback. Installed inference
libraries and Python stay outside the bundle. Project/model storage is independent
of runtime removal. Builds use ad-hoc signing and are not Apple-notarized.


## Windows runtime ownership

Inno Setup owns the per-user installation, native launcher, shortcuts and private
runtime directory. `packaging/windows/Launcher.cs` creates a pending uv environment
from the bundled wheel and selected extras, verifies package metadata, and activates it
only when Inno finishes copying files. It also launches the installed application
and provides setup rollback. Python 3.11, downloaded dependencies and installation
records belong to `{app}/runtime`; user projects and trained models do not.
Inno coordinates uninstallation, and native runtime locks protect active processes.

The installed Windows launcher also owns the Start menu's EXHALE Setup window.
Reconfiguration uses the same private uv and transactional runtime manager while
pinning the installed application version. Mac setup uses its runtime driver's
configure operation to retain application updates when changing backends or
repairing an existing runtime.

Both native distributions expose their launcher/setup release version separately
from the runtime application version. The launcher passes its version to normal
launches and candidate metadata checks. Application release requirements live in
`exhale/launcher_requirements.json`; release checks compare the target tag's
requirements before offering an update, and the candidate checks its packaged
requirements before activation. Linux uv tool installations use their own updater.

Segmentation editing help lives in a separate nonmodal, scrollable dialog. The
viewer resolves right-button brush inversion using the selected tool’s size. The
controller remembers separate drawing and erasing diameters for the shared input.
Each stroke is committed by the edit session as one undoable operation.

Rectangular segmentation selection is a transient Qt canvas overlay, intercepting
Shift drags before Napari navigation. The edit session resolves intersected pixel
IDs; the controller handles pending disconnections before changing selection.
It does not change labels, revisions, undo history or project dirty state.

Brush drawing allocates one new ID per stroke when selection is empty. Splitting
uses the stroke to identify its targets and commits all successful divisions in
one atomic command, preserving foreground pixels and untouched segments.
StarDist inference thresholds are method options; their initial values are read
from the bundled model metadata without importing a neural-network runtime.

Segmentation stroke completion is queued until Napari has released its drag
generator. Disconnection questions and edit-error dialogs may run nested Qt event
loops; opening them inside that generator would allow mouse events to re-enter it.
Cancellation or a changed editing session discards a pending completion.


## Assisted outlines and calibration

`analysis.boundaryfitting.fit_outline` searches near each closed drawn contour
along its smoothed outward normals. Gaussian derivatives (sigma 1.5 pixels) favor
bright-to-dark transitions parallel to the drawing. Edge rewards are capped
relative to the 90th percentile of positive normal gradients, reducing the effect
of extreme bright spots. A cyclic dynamic program penalizes distance from the
drawing and variation between neighboring displacements; a cyclic second-difference
regularizer smooths displacement bending without contracting the original curve.
Normals use approximately one-pixel arc-length contour samples. Both the first
and last samples participate in the optimization, with no special seam.

Only the maximum adjustment distance is exposed, initially eight pixels. Hard
inward/outward bounds and protected pixels apply to the rasterized result.
Components and holes are preserved by reducing deformations that would change
topology; an unsafe deformation leaves the original region unchanged. The method
uses the active mask's original nuclei source, independently of viewer gain or
transformation. It mutates neither input nor saved state.

The earlier pixel-mask edge/region evolution methods remain in `fit_boundary`
for offline comparisons. `analysis.boundarycalibration` creates perturbed outlines,
separates segments into training/validation groups, and chooses legacy parameters
from training scores only. `tools/fit_boundary_parameters.py` writes separate
reports without saving projects or changing masks.

Outline gestures show an open line until release, then use non-zero winding fill:
same-direction overlaps stay filled, opposite-direction inner loops form holes
even where they touch an outer edge.

Fitted outlines apply on release as one ordinary undoable edit, using the same
protection, selection and disconnection rules as manual outlines. There is no
separate confirmation or pending fitted-preview state. Brush size and outline
controls share a compact tool-options stack. The earlier pixel-mask fitters remain
available to offline experiments only.

## Atomic output permissions

Project metadata, analysis sidecars, training exports and downloaded models use
`fileio` staging paths beside their destination. Ordinary creation permissions
allow the parent default ACL and process umask to govern published output; private
tempfile permissions must not survive into permanent files or directories.
Writers publish only completed output and clean up failures.

## MONAI U-Net segmentation

The `monai` method reuses the shared segmentation worker, batch queue, candidate
history, editing and snapshot persistence. `segmentation_monai` owns only inference
and model-specific conversion to instance labels. Neural imports occur when a
run starts; registry/Options setup and loading saved masks require no model runtime.

The versioned model has one input and background/interior/boundary outputs, using
MONAI's residual 2-D U-Net (channels 16/32/64/128, strides 2/2/2, two residual units).
After shared percentile clipping (default 99.9), normalize input over its full
minimum/maximum range. Infer 256×256 overlapping tiles with Gaussian blending of
logits at 50% overlap; retain original dimensions, then apply softmax and watershed
once for the entire map. Check cancellation before each tile and before watershed.

Foreground probability must exceed 0.5; interior seeds use the editable threshold
(default 0.5). Remove seed regions under three pixels and supply a distance-maximum
seed in any remaining unseeded foreground component. Watershed uses the predicted
boundary channel; the editable minimum nucleus area (default 20 pixels) applies
to foreground components and final instances. This inference conversion remains
separate from the later editable expansion and minimum-area filter.

Strict weights-only loading and file/device caching prevent accidental random
initialization or repeat loading in a batch. Results record the downloaded model's
SHA-256 and inference parameters through the existing model/provenance contract.
All four segmentation methods acquire their pinned weights through the common
verified model store. Only small configuration and metadata files remain bundled.

## Quick Solo layer viewing

The layer mode button cycles Normal → Add → Solo → Normal. Solo is an Exhale
presentation mode, rendered using Normal blending with every other user layer
hidden; it is never passed to Napari as a blending enum. The backing image and
editing decorations remain outside the user-layer isolation mechanism.

`NapariHelper` preserves the requested visibility of all user layers during Solo.
Layer checkboxes and serialized presentation use those requested values, not the
temporary render visibility. Entering Solo on another layer advances the previous
Solo layer to Normal. Any visibility checkbox toggle ends Solo and restores the
other requested states before applying that toggle. Colors, gain and opacity keep
working normally. The layer list updates mode icons in place without rebuilding
rows or moving focus.

The existing presentation field stores `blending: "solo"` for the one isolated
layer. Restore base/comparison settings in either group without losing a Solo
layer omitted from a partial update. Clear isolation before replacing pooled
sample/mask data, then restore the new context's saved settings. No project format
version change is needed.

The lightweight clustering viewer shares one map presentation and one cluster
presentation across element switches, with separate color controls. Saved clustering
outputs can also be added as removable read-only overlays in the Segmentation viewer;
selected overlay identities and colors are stored in its layer settings.

## SMP U-Net segmentation

The `smp` method uses Donglin's XRF-trained SMP U-Net with a ResNet18 encoder,
three repeated grayscale input channels and background/interior/boundary outputs.
The loader restores mean/std buffers and all network weights strictly from the
checkpoint. Construct the encoder with `encoder_weights=None`: inference must
not acquire ImageNet weights. Only ResNet18 is supported; the UI exposes no encoder choice.

Default preprocessing retains the full raw range (no percentile clipping), then
normalizes to [0, 1], matching the supplied prediction script. The shared
`segmentation_monai.segment_unet` performs 50%-overlap Gaussian blending of logits
with the checkpoint's patch size (256), followed by one whole-image softmax and
watershed conversion. Options retain independent seed-threshold and minimum-area
values for SMP and MONAI. Both support CPU/CUDA and cancellation between tiles.

The 49,958,075-byte model is fetched through the existing verified model store,
independently of application releases; it is not bundled. Results record the
model-content SHA-256 and inference options. The optional `smp` extra supplies
SMP, TorchVision, PyTorch and MONAI. Native installers include it in the existing
PyTorch selection. The segmentation queue, candidates, editing, exports and
project persistence use the same contracts as the other segmentation methods.

## Shared segmentation model storage

All segmentation weights use `model_store` and the configured application model
directory. Workers acquire and verify the method checkpoint before inference,
using the same progress, cancellation and error flow for every method. Model
preparation supports `stardist`, `monai`, `cellpose` and `smp` release assets.
No binary weights are packaged in Exhale. StarDist's config and default thresholds
remain bundled so method options work without downloading or importing a backend;
its model-content identity still includes those files and the downloaded weights.
MONAI's architecture/integrity metadata remain bundled as documentation of the
expected checkpoint. Source and installed applications use the same model paths.
