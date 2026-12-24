"""Publication output for PCA scree and element scatter."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from qtpy import QtWidgets

from exhale.analysis.chart_export import Chart, chart_layout, export_chart
from exhale.analysis.matrix_export_dialog import MatrixExportDialog
from exhale.data.plotsettings import MatrixPlotSettings, MatrixPublicationSettings

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_log_scree_and_points_use_vector_marks_without_appearance_controls(tmp_path):
    publication = MatrixPublicationSettings()
    settings = MatrixPlotSettings(color_bar_position="left")
    x = np.arange(1, 4)
    for spec in (
        Chart(x, x, "Fe", "Zn"),
        Chart(
            x,
            np.array([100.0, 0.0, 0.0]),
            "Component",
            "Squared signal (%)",
            scree=True,
            log_y=True,
        ),
    ):
        dialog = MatrixExportDialog(publication, settings, spec)
        assert dialog.appearanceGroup.isHidden()
        dialog.accept()
        assert settings.color_bar_position == "left"
        path = tmp_path / "plot.svg"
        export_chart(spec, publication, settings, path)
        svg = path.read_text()
        assert "<image" not in svg
        assert spec.x_label in svg and spec.y_label in svg
        if spec.scree:
            layout = chart_layout(spec, publication, settings)
            assert [label for _, label in layout.x_ticks] == ["1", "2", "3"]
            assert layout.y_range[0] < 2 < layout.y_range[1]


def test_density_export_orientation_dimensions_and_optional_bar(tmp_path):
    publication = MatrixPublicationSettings()
    settings = MatrixPlotSettings(width_mm=101.6, height_mm=76.2, dpi=150)
    edges = np.arange(3)
    spec = Chart(
        edges, edges, "Fe", "Zn", density=np.array([[1.0, 0.0], [0.0, 0.0]]), levels=(0.0, 1.0)
    )
    dialog = MatrixExportDialog(publication, settings, spec)
    assert not dialog.appearanceGroup.isHidden()
    assert dialog.palette.isHidden() and not dialog.colorBarPosition.isHidden()
    for position in ("left", "right", "hidden"):
        settings.color_bar_position = position
        layout = chart_layout(spec, publication, settings)
        if position == "hidden":
            assert layout.bar is None
        elif position == "left":
            assert layout.bar.right() < layout.plot.left()
        else:
            assert layout.bar.left() > layout.plot.right()
        path = tmp_path / "density.png"
        export_chart(spec, publication, settings, path)
        with Image.open(path) as image:
            assert image.size == (600, 450)
            r = layout.plot
            x = round((r.left() + r.width() / 4) * 150 / 72)
            assert image.getpixel((x, round((r.top() + r.height() / 4) * 150 / 72)))[0] == 255
            assert image.getpixel((x, round((r.bottom() - r.height() / 4) * 150 / 72)))[0] == 0
    export_chart(spec, publication, settings, tmp_path / "density.pdf")
    assert (tmp_path / "density.pdf").read_bytes().startswith(b"%PDF")


def test_scatter_uses_all_pairs_and_exports_the_same_fit_for_density_and_points(tmp_path):
    from dataclasses import replace

    from exhale.analysis.scatter import prepare_scatter

    x = np.arange(100_005, dtype=float)
    y = 8 - 2 * x
    y[0] = np.nan
    x[1] = np.inf
    for bins in (None, 40):
        result = prepare_scatter(x, y, ("Zn", "Fe"), bins)
        assert result.count == 100_003
        if bins is None:
            assert len(result.chart.x) == result.count
        assert result.correlation == -1
        assert result.trend.upper_right
        np.testing.assert_allclose(result.trend.y, [4, 8 - 2 * 100004])
        spec = replace(result.chart, trend=result.trend)
        path = tmp_path / "trend.svg"
        export_chart(spec, MatrixPublicationSettings(), MatrixPlotSettings(), path)
        assert "Pearson r = -1" in path.read_text()
    assert prepare_scatter(np.ones(3), np.arange(3), ("X", "Y")).trend is None
