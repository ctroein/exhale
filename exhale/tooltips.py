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
    "elementCorrelationTab": "Pairwise correlations between element maps in a sample.",
    "elementScatterTab": "Compare intensities between two elements in a sample.",
    "sampleSimilarityTab": (
        "Compare samples using their within-sample element-correlation patterns."
    ),
    "clusterDistanceTab": (
        "Compare mean nearest-centroid distances between segmented element clusters."
    ),
}

MAIN_WINDOW = {
    "dataRootLabel": "Common source-data directory used to shorten displayed file paths.",
    "resolutionValue": "Physical size represented by one image pixel; used when drawing scale bars.",
    "resolutionUnits": "Physical size represented by one image pixel; used when drawing scale bars.",
    "addProjectFilesButton": "Import HDF5 files as separate samples or TIFF files as one sample.",
    "sampleTree": "Drop source files here to add samples, or select a sample to edit its settings.",
    "addSampleFilesButton": "Add source files to the selected sample.",
    "removeButton": (
        "Remove the selected sample or file from the project. Files on disk are not deleted."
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
    "analysisReferenceCombo": "Element map to add to the viewer.",
    "analysisAddReference": "Add the selected element map as a layer.",
    "analysisComparisonCombo": "Saved mask to add as a comparison layer.",
    "analysisClusteringCombo": "Saved element clustering to add as a layer.",
    "analysisAddClustering": "Add the selected clustering as a layer.",
    "analysisAddComparison": "Add the selected mask as a comparison layer.",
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
    "clusteringOptions": "Configure clustering across the project.",
    "clusteringUseForAnalysis": "Use this method’s results for segmentation layers and Cluster distances.",
    "clusteringRemove": "Delete results and settings for this method across all samples.",
    "clusteringRun": "Cluster all enabled element maps in this sample.",
    "clusteringMethodCombo": "Method to view, configure and run. The checkmark identifies the method used for analysis.",
    "clusteringBatch": "Choose samples to cluster with the current method and options.",
    "clusteringAbort": "Stop clustering and cancel remaining batch samples.",
    "clusteringElementCombo": "Element map and clusters to display.",
    "clusteringMapVisible": "Show the transformed element map.",
    "clusteringClustersVisible": "Show this element’s clusters.",
    "clusteringOpacity": "Opacity of the cluster overlay.",
    "clusteringExport": "Export all element maps, cluster labels and measurements for the selected sample and the selected method.",
    "clusteringSaveView": "Save current view",
    "clusteringFit": "Fit image to view",
    "analysisSaveView": "Save current view",
    "analysisFit": "Fit image to view",
    "showElementCorrelationValues": "Show correlation coefficients inside matrix cells.",
    "elementCorrelationPalette": "Choose the color scale used for correlation values.",
    "copyElementCorrelationTable": "Copy the correlation matrix as tab-separated text.",
    "saveElementCorrelationPlot": "Save the current plot as a PNG or SVG image.",
    "elementScatterBins": (
        "Number of bins along each axis; the two-dimensional grid contains this number squared "
        "of cells. Higher values refine the smoothed density estimate."
    ),
    "saveElementScatterPlot": "Save the current plot as a PNG or SVG image.",
    "sampleSimilaritySamples": (
        "Select at least two samples. Only active elements common to every selection are compared."
    ),
    "sampleSimilarityExcluded": (
        "Elements omitted because they are unavailable or inactive in one or more selected "
        "samples. The second column shows their availability."
    ),
    "showSampleSimilarityValues": "Show correlation coefficients inside matrix cells.",
    "sampleSimilarityPalette": "Choose the color scale used for correlation values.",
    "copySampleSimilarityTable": "Copy the correlation matrix as tab-separated text.",
    "saveSampleSimilarityPlot": "Save the current plot as a PNG or SVG image.",
    "showClusterDistanceValues": "Show distances, normalized distances or null-model percentiles inside matrix cells.",
    "clusterDistanceSecondary": "Show the spread of observed nearest-cluster distances.",
    "clusterDistanceValue": (
        "Show distances in project units or pixels, null-model normalized distances, "
        "or null-model percentiles among random placements "
        "within the union of segmented cluster masks."
    ),
    "clusterDistancePalette": "Choose the sequential color scale used for distances.",
    "copyClusterDistanceTable": "Copy the directed distance matrix as tab-separated text.",
    "saveClusterDistancePlot": "Save the current matrix as PDF, PNG or SVG.",
}

IMAGE_SETTINGS_DIALOG = {
    "composeScalebarColor": "Choose the scale-bar color.",
    "composeScalebarBgColor": "Choose the scale-bar background color.",
    "composePanelLabelColor": "Choose the panel-label color.",
    "composeElementLabelsColored": "Color each element label using that element's image color.",
    "composeDPI": "Raster resolution used when exporting the composed image to PDF.",
    "applyProjectDefaults": "Replace this image's presentation settings with the project defaults.",
    "useAsProjectDefaults": (
        "Use this image's presentation settings as defaults for new images in this project."
    ),
}

ANALYSIS_SETTINGS_DIALOG = {
    "clusterMinK": "Range of intensity-class counts considered for each element map.",
    "clusterMaxK": "Range of intensity-class counts considered for each element map.",
}

ABUNDANCE_CLUSTERING_OPTIONS_DIALOG = {
    "restoreAuto": "Restore automatically estimated cutoffs for every sample and element.",
    "minClusterSize": "Minimum number of above-cutoff pixels retained as one cluster.",
    "linkRadius": "Maximum distance between linked pixels.",
    "cutoffScale": "Multiple used when an Auto estimate is unavailable.",
    "prominence": "Merge peaks whose abundance prominence is below this multiple of s.\nLarger values merge more groups.",
    "thresholdTable": (
        "Rows are samples; columns are elements. Clear Auto to set a manual cutoff multiple."
    ),
    "cutoffDetails": "Calculation details for this sample. Select text to copy it.",
}

SEGMENTATION_OPTIONS_DIALOG = {
    "monaiSeedThreshold": "Minimum interior probability for starting a segment.",
    "monaiMinSize": "Discard predicted MONAI U-Net nuclei smaller than this many pixels.",
    "probThreshold": "Lower values admit more candidate nuclei; higher values require greater confidence.",
    "nmsThreshold": "Higher values allow more overlap between accepted StarDist nuclei.",
    "cellposeMinSize": "Discard Cellpose nuclei smaller than this many pixels.",
    "cellpose3MinSize": "Discard Cellpose nuclei smaller than this many pixels.",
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
