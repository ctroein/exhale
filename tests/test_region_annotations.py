"""Verify sample annotation import and project-owned label persistence."""

import numpy as np
import pytest
from tifffile import imwrite

from exhale.data.projectdata import ProjectData
from exhale.data.region_annotations import import_annotation
from exhale.project.projectio import load_project, save_project


def test_annotation_survives_without_original_tiff(tmp_path):
    source = tmp_path / "Tissue regions.tif"
    labels = np.array([[0, 7, 7], [12, 12, 0]], dtype=np.uint16)
    imwrite(source, labels)
    project_dir = tmp_path / "project"
    data = ProjectData()
    sample = data.create_sample("Sample", "sample")
    sample.shape = labels.shape
    annotation = import_annotation(source, sample.shape, project_dir)
    sample.region_annotations[annotation.annotation_id] = annotation
    source.unlink()
    project_file = project_dir / "project.xhp"
    save_project(data, project_file)
    restored = ProjectData()
    assert load_project(restored, project_file, open_files=False) == []
    saved = restored.samples["sample"].region_annotations[annotation.annotation_id]
    assert saved.name == "Tissue regions"
    np.testing.assert_array_equal(saved.labels, labels)
    assert not saved.labels.flags.writeable


def test_annotation_import_rejects_mismatched_shape_and_fractional_data(tmp_path):
    source = tmp_path / "labels.tif"
    imwrite(source, np.zeros((2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="sample uses"):
        import_annotation(source, (2, 4), tmp_path)
    imwrite(source, np.zeros((2, 3), dtype=float))
    with pytest.raises(ValueError, match="integer"):
        import_annotation(source, (2, 3), tmp_path)
    assert not (tmp_path / "region-annotations").exists()
