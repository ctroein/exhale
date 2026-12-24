"""Central catalogue and application helpers for static interface tooltips."""

from qtpy import QtCore, QtWidgets

MAIN_WINDOW_TABS = {
    "projectDataTab": "Organize samples, source files and element selection.",
    "dataTab": "Adjust element-map presentation and compose 3-channel images.",
    "clusteringTab": "Cluster element maps by intensity.",
    "analysisTab": "Segment nuclei, refine masks and inspect element maps.",
    "correlationsTab": (
        "Explore correlations, intensity relationships and distances between segmented clusters."
    ),
}

CORRELATION_TABS = {
    "regionMeasurementsTab": "Measure element abundance in reviewed nuclei and surrounding rings.",
    "elementPcaTab": "Explore element loadings and where each principal component appears.",
    "elementCorrelationTab": "Pairwise correlations between element maps in a sample.",
    "elementScatterTab": "Compare intensities between two elements in a sample.",
    "sampleSimilarityTab": (
        "Compare samples using their within-sample element-correlation patterns."
    ),
    "clusterDistanceTab": (
        "Compare mean nearest-centroid distances between segmented element clusters."
    ),
}

_REGION_RING = (
    "Measure a ring outside each nucleus, up to this distance in pixels.\n"
    "Each pixel belongs to the nearest nucleus. Set to zero for nuclei only."
)
_REGION_ANNOTATION = (
    "Assign each nucleus the annotation label covering the most pixels.\n"
    "Ties leave the label blank. Rings inherit the nucleus’s label."
)

_EXPORT_VIEW = "Export the visible image and layers as PDF, PNG or SVG."

MAIN_WINDOW = {
    "dataRootLabel": "Common source-data directory used to shorten displayed file paths.",
    "resolutionValue": "Physical size represented by one image pixel; used when drawing scale bars.",
    "resolutionUnits": "Physical size represented by one image pixel; used when drawing scale bars.",
    "addProjectFilesButton": "Import HDF5 files as separate samples or TIFF files as one sample.",
    "sampleTree": "Drop source files here to add samples, or select a sample to edit its settings.",
    "addSampleFilesButton": "Add source files to the selected sample.",
    "removeButton": (
        "Remove selected samples and files from the project (Delete). Files on disk are kept."
    ),
    "sampleElementsHelp": "How project defaults and sample element choices work.",
    "projectElementsHelp": "How project defaults and sample element choices work.",
    "channelsLabel": (
        "Set which elements samples use by default. Sample-specific choices take precedence."
    ),
    "refreshChannelsButton": "Sort selected elements first",
    "loadedFileComboBox": "Select the sample whose element maps and composed images are shown.",
    "label": (
        "Choose whether each element follows the project setting, is included in this sample, "
        "or is excluded from it."
    ),
    "composeLayoutCB": "Choose how the selected element maps are arranged in the composed image.",
    "composeColors": "Choose a color scheme for the composed image.",
    "addImageButton": "Create a blank composed image for the selected sample.",
    "deleteImageButton": "Delete the selected composed image.",
    "imageSettingsScopeCombo": (
        "Choose whether edits affect this element throughout the sample or only in the current "
        "image."
    ),
    "elementName": "Display name for the element in the selected settings scope.",
    "showSingleElementButton": "Toggle between the adjusted element map and the composed image.",
    "elementNormalizer": "Transformation applied before displaying or composing the element map.",
    "gammaValue": "Exponent applied after scaling values to the display range.",
    "elementNormalizeMin": (
        "Values at or below this limit are mapped to the bottom of the display range."
    ),
    "elementNormalizeMax": (
        "Values at or above this limit are mapped to the top of the display range."
    ),
    "elementPercButton": "Set the display limits to the 5th and 95th percentiles.",
    "elementSDButton": "Set the display limits to the mean plus or minus three standard deviations.",
    "analysisSampleComboBox": "Choose a sample to segment or inspect.",
    "analysisPipelineComboBox": "Method used for the next segmentation run.",
    "analysisChNuclei": "Element map used to detect nuclei (usually P).",
    "analysisMaskCombo": "Choose the mask to view or edit.",
    "analysisMaskName": "Name of the selected segmentation mask.",
    "analysisCreateMask": "Create an empty mask for manual annotation.",
    "analysisRemoveMask": "Delete the selected mask.",
    "analysisRestoreMask": "Restore the last mask removed from this sample.",
    "analysisReviewedForTraining": "Mark this mask as reviewed for training and analysis.",
    "analysisKeepMask": "Protect this mask from automatic history cleanup.",
    "analysisAddLayer": "Add an element map, saved mask, clustering result or annotation to the viewer.",
    "analysisAbort": "Stop after the current inference call and cancel remaining batch samples.",
    "analysisBatch": "Choose samples to segment with the current method and options.",
    "analysisRun": "Run segmentation for this sample.",
    "analysisOptions": "Configure the selected segmentation method.",
    "analysisExport": "Export the edited segmentation as a TIFF image, before post-processing.",
    "analysisToolSelect": "Select (S). Ctrl+click toggles segments. Shift+drag selects a rectangle; Ctrl+Shift adds.",
    "analysisToolOutline": "Outline (O). Draw a new segment; Shift adds to the selected segment, Ctrl subtracts.",
    "analysisToolBrushDraw": "Brush draw (B). Create a segment or paint into the selected one; use the right button to erase.",
    "analysisToolBrushErase": "Brush erase (E). Erase from selected segments; use the right button to draw.",
    "analysisUndo": "Undo the last edit",
    "analysisRedo": "Redo the undone edit",
    "analysisToolSplit": "Split segment (X). Draw a dividing stroke through segments to split them.",
    "analysisMergeSegments": "Merge selected segments (M).",
    "analysisDeleteSegment": "Delete selected segments (Delete).",
    "analysisEditingHelp": "Editing controls and keyboard shortcuts.",
    "analysisFitOutline": "Fit the drawn outline to features in the original nuclei element map.",
    "analysisOutlineDistance": "Maximum inward or outward adjustment from the drawn outline, in image pixels.",
    "analysisBrushSize": "Brush or eraser diameter in image pixels.",
    "analysisAcceptEdits": "Accept the working changes as a corrected mask.",
    "analysisRejectEdits": "Discard all changes in this editing session.",
    "analysisProtectSegments": "Keep other segments unchanged when drawing or brushing.",
    "analysisDisconnectedParts": "Choose how to handle separate parts created by an edit.",
    "analysisMinimumArea": "Remove segments smaller than this area, in pixels.",
    "analysisExpansion": "Expand (+) or shrink (−) segment boundaries before area filtering.",
    "clusteringSampleComboBox": "Select the sample whose element maps are clustered.",
    "clusteringUseForAnalysis": "Use this clustering method for analysis across all samples.",
    "clusteringRemove": "Delete results and settings for this method across all samples.",
    "clusteringRun": "Cluster all enabled element maps in this sample.",
    "clusteringMethodCombo": "Method to view, configure and run. The checkmark identifies the method used for analysis.",
    "clusteringBatch": "Cluster enabled element maps across all samples.",
    "clusteringAbort": "Stop clustering and keep completed samples.",
    "clusteringElementCombo": "Element map and clusters to display.",
    "clusteringMapVisible": "Show the transformed element map.",
    "clusteringClustersVisible": "Show this element’s clusters.",
    "clusteringOpacity": "Opacity of the cluster overlay.",
    "clusteringExport": (
        "Export cluster label TIFFs and measurement CSVs for all elements "
        "in the selected sample and clustering method."
    ),
    "clusteringLowPercentile": "Intensity percentile for candidate cluster pixels.",
    "clusteringHighPercentile": "Intensity percentile for the seeds that retain connected candidates.",
    "clusteringTexturePercentile": "Percentile cutoff for relative local contrast.",
    "clusteringTextureSigma": "Gaussian sigma used to measure contrast. Intensity thresholds use the raw map.",
    "clusteringHistogramBins": "Number of intensity histogram bins used to choose the cutoff.",
    "clusteringMorphology": "Compare cluster size and shape across elements in this result.",
    "clusteringSaveView": _EXPORT_VIEW,
    "clusteringFit": "Fit image to view",
    "analysisSaveView": _EXPORT_VIEW,
    "analysisFit": "Fit image to view",
    "showElementCorrelationValues": "Show correlation coefficients inside matrix cells.",
    "elementCorrelationMethod": (
        "Pearson measures linear association. Spearman uses pixel ranks.\n"
        "Split shows Pearson above the diagonal and Spearman below.\n"
        "Manders shows the fraction of positive signal in the row element "
        "that lies within the column element’s clusters."
    ),
    "clusterDistanceRadius": "Maximum distance between two cluster centroids, in image pixels.",
    "regionRingLabel": _REGION_RING,
    "regionRingWidth": _REGION_RING,
    "regionAnnotationLabel": _REGION_ANNOTATION,
    "regionAnnotation": _REGION_ANNOTATION,
    "regionCountClusters": (
        "Use the clustering method marked for analysis.\n"
        "Count each cluster once in every region it overlaps.\n"
        "Also report the number of cluster pixels in each region and their mean abundance."
    ),
    "regionExport": "Export all measured regions and elements for this sample as CSV.",
    "elementCorrelationRegion": (
        "Restrict the analysis to the full map, the union of selected elements’ clusters, "
        "or nuclei from the mask marked as reviewed."
    ),
    "elementScatterRegion": "Use the full map, clusters of all selected elements, or reviewed nuclei.",
    "elementScatterTrend": "Fit a straight line to Y as a function of X using all finite pixel pairs.",
    "elementScatterBlockTest": (
        "Test for positive Pearson association across the full maps. "
        "Shuffle complete blocks of the second element 199 times using a fixed seed."
    ),
    "elementScatterBlockSize": "Width and height of each block in pixels.",
    "elementCorrelationMasks": (
        "Compare where elements form clusters using the method marked for analysis. "
        "Pearson and Spearman coincide for binary masks."
    ),
    "elementCorrelationPalette": "Choose the color scale used for correlation values.",
    "copyElementCorrelationTable": "Copy the correlation matrix as tab-separated text.",
    "saveElementCorrelationPlot": "Export the current matrix as PDF, PNG or SVG.",
    "elementScatterBins": (
        "Number of bins along each axis; the two-dimensional grid contains this number squared "
        "of cells. Higher values refine the smoothed density estimate."
    ),
    "saveElementScatterPlot": "Export the scatter plot as PDF, PNG or SVG.",
    "pcaExportScree": "Export the scree plot as PDF, PNG or SVG.",
    "sampleSimilaritySamples": (
        "Select at least two samples. Only active elements common to every selection are compared."
    ),
    "sampleSimilarityExcluded": (
        "Elements omitted because they are unavailable or inactive in one or more selected "
        "samples. The second column shows their availability."
    ),
    "showSampleSimilarityValues": "Show correlation coefficients inside matrix cells.",
    "sampleSimilarityPalette": "Choose the color scale used for correlation values.",
    "sampleSimilarityCohort": "Summarize element pairs or compare the selected samples and groups.",
    "pcaExportMap": "Export the component values as a floating-point TIFF image.",
    "pcaUseMasks": "Use cluster presence from the clustering method marked for analysis.",
    "pcaScale": "Divide each map by its standard deviation. Constant maps use a scale of one.",
    "pcaCenter": "Subtract each map’s mean before fitting. With centering off, the origin is zero.",
    "pcaComponentStats": "Moran’s I measures spatial autocorrelation between horizontal and vertical neighbours.",
    "copySampleSimilarityTable": "Copy the correlation matrix as tab-separated text.",
    "saveSampleSimilarityPlot": "Export the current matrix as PDF, PNG or SVG.",
    "showClusterDistanceValues": "Show distances, normalized distances or null-model percentiles inside matrix cells.",
    "clusterDistanceSecondary": "Show the spread of observed nearest-cluster distances.",
    "clusterDistanceValue": (
        "Show distances in project units or pixels, null-model normalized distances, "
        "or null-model percentiles among random placements "
        "within the union of segmented cluster masks."
    ),
    "clusterDistancePalette": "Choose the sequential color scale used for distances.",
    "copyClusterDistanceTable": "Copy the directed distance matrix as tab-separated text.",
    "saveClusterDistancePlot": "Export the current matrix as PDF, PNG or SVG.",
}

COHORT_DIALOG = {
    "cohortGroups": "Give samples a group name. Leave a group blank to exclude that sample from the group comparison.",
    "cohortSaveGroups": "Store these group assignments in the project.",
    "cohortSummary": "Summarize each element pair across the selected samples.",
    "cohortCompare": (
        "Compare two groups with a two-sided Mann–Whitney U test and Benjamini–Hochberg "
        "adjustment across tested pairs. Each sample is one independent observation."
    ),
    "cohortMantel": "Compare the samples’ correlation patterns by permuting element identities.",
}

CLUSTER_MORPHOLOGY_DIALOG = {
    "morphologyClusters": "Select a cluster to locate it on the map.",
    "morphologyExport": "Export one CSV with clusters for all elements of this sample and method.",
}

_ECCENTRICITY_HELP = "0 is circular. Values near 1 indicate an elongated cluster."
_SOLIDITY_HELP = "Fraction of the cluster’s convex hull occupied by its pixels."
MORPHOLOGY_SUMMARY_COLUMNS = {
    "Middle 50% (px²)": "Range from the 25th to the 75th percentile of cluster area.",
    "Median eccentricity": _ECCENTRICITY_HELP,
    "Median solidity": _SOLIDITY_HELP,
}
MORPHOLOGY_CLUSTER_COLUMNS = {
    "Eccentricity": _ECCENTRICITY_HELP,
    "Solidity": _SOLIDITY_HELP,
    "Nuclei": "Fraction of cluster pixels inside nuclei.",
    "Perinuclear": "Fraction of cluster pixels in the rings outside nuclei.",
    "Extracellular": "Fraction of cluster pixels outside both nuclei and rings.",
}

PROJECT_SCALE_BAR = (
    "Set visibility for this plot type. Position and colors are shared across the project."
)
IMAGE_SCALE_BAR = "Labels and scale bar"
SCALE_BAR_CONTROLS = {
    "barColor": "Choose the color of the scale bar and its label.",
    "backgroundColor": "Choose the color behind the scale bar and its label.",
    "position": "Choose the corner for the scale bar.",
}

IMAGE_SETTINGS_DIALOG = {
    "composePanelLabelColor": "Choose the panel-label color.",
    "composeElementLabelsColored": "Color each element label using that element's image color.",
    "labelSize": "Size of all labels at the current preview width. The size scales with the figure.",
}

CELLPOSE3_TRAINING_DIALOG = {
    "baseCheckpoint": (
        "Starting weights for this training run. Choose the distributed model, "
        "a previous run in this project, or another Cellpose 3 checkpoint."
    ),
}

SEGMENTATION_OPTIONS_DIALOG = {
    "monaiSeedThreshold": "Minimum interior probability for starting a segment.",
    "monaiMinSize": "Discard predicted MONAI U-Net nuclei smaller than this many pixels.",
    "probThreshold": "Lower values admit more candidate nuclei; higher values require greater confidence.",
    "nmsThreshold": "Higher values allow more overlap between accepted StarDist nuclei.",
    "cellposeMinSize": "Discard Cellpose nuclei smaller than this many pixels.",
    "cellpose3MinSize": "Discard Cellpose nuclei smaller than this many pixels.",
    "cellpose3Checkpoint": "Model used for both single-sample and batch Cellpose 3 runs in this project.",
    "flowThreshold": "Reject masks whose flow error exceeds this threshold.",
    "cellpose3FlowThreshold": "Reject masks whose flow error exceeds this threshold.",
    "cellprobThreshold": "Lower values include more pixels in predicted masks.",
    "cellpose3CellprobThreshold": "Lower values include more pixels in predicted masks.",
    "smpSeedThreshold": "Minimum interior probability for starting a segment.",
    "smpMinSize": "Discard predicted SMP U-Net nuclei smaller than this many pixels.",
}

SETTINGS_DIALOG = {
    "automaticUpdatesCheckBox": (
        "Check for stable Exhale releases while the application is running, at most once "
        "every 24 hours. Updates are installed only when you request them."
    ),
    "checkUpdatesButton": "Check PyPI for a newer stable release compatible with this Python.",
    "modelDirectoryEdit": "Models are downloaded here when first needed for segmentation.",
    "modelDirectoryBrowse": "Choose the directory for downloaded trained models.",
    "saveProjectOnExitCheckBox": (
        "Save changes to an existing project when Exhale closes, without asking first."
    ),
    "autosaveProjectCheckBox": (
        "Write a separate recovery file while editing. The saved project is not replaced."
    ),
}

PCA_SCREENSHOT = "Export the full component plot as PDF, PNG or SVG"
SCATTER_FIT = "Fit the data to the plot area"

IMAGE_CANVAS_FIT = "Fit the full image (Home)"
IMAGE_ELEMENT_ADJUST = "Edit this element's presentation while keeping the composed image visible."
IMAGE_BORDER_COLOR = "Choose the border color for the composed image."
IMAGE_SHOW_COMPOSED = "Show the composed image and hide the element histogram and settings."
IMAGE_ELEMENT_COLOR = "Choose color for this element in the composed image."
LAYER_DRAG = "Drag to reorder"
LAYER_VISIBLE = "Show layer"
LAYER_OPACITY = "Opacity"
LAYER_BLENDING = {
    "normal": "Normal alpha blending. Click for Add mode.",
    "add": "Add this layer's RGB values to the layers below it. Click for Solo mode.",
    "solo": "Solo: show only this layer. Click for Normal mode; toggling a visibility checkbox also ends Solo.",
}
CLUSTERING_BLENDING = {
    "normal": "Normal alpha blending. Click for Add mode.",
    "add": "Add cluster colors to the map. Click for Normal mode.",
}
LAYER_GAIN = "Increase the display brightness of the raw nuclei or tissue layer."
LAYER_LABEL_COLOR = {
    "categorical": "Categorical colors. Click for a monochrome mask; use the menu to choose a palette.",
    "mask": "Monochrome mask. Click for a monochrome scale; use the menu to choose a color.",
    "monochrome": "Monochrome scale. Click for categorical colors; use the menu to choose a color.",
}
LAYER_COLOR = "Choose color"


def apply_tooltips(root: QtCore.QObject, catalogue: dict[str, str]) -> None:
    """Apply static tooltips by object name and reject stale catalogue entries."""
    for object_name, text in catalogue.items():
        target = root.findChild(QtCore.QObject, object_name)
        if target is None:
            raise AttributeError(f"Tooltip target {object_name!r} was not found")
        target.setToolTip(text)


def apply_tab_tooltips(
    root: QtCore.QObject,
    tabs: QtWidgets.QTabWidget,
    catalogue: dict[str, str],
) -> None:
    """Apply tab-bar tooltips to pages found by object name."""
    for object_name, text in catalogue.items():
        page = root.findChild(QtWidgets.QWidget, object_name)
        if page is None or tabs.indexOf(page) < 0:
            raise AttributeError(f"Tooltip tab {object_name!r} was not found")
        tabs.setTabToolTip(tabs.indexOf(page), text)
