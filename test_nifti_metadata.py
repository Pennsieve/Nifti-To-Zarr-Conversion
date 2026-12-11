"""Tests for processor/nifti_metadata.py (run: python -m pytest test_nifti_metadata.py)."""
import gzip
import io
import os
from itertools import permutations, product

import nibabel as nib
import numpy as np
import pytest

from processor.nifti_metadata import decompress_prefix, header_metadata, read_header_bytes


def _affine(perm, signs, zooms=(0.5, 0.7, 2.0)):
    a = np.zeros((4, 4))
    for j, (i, s) in enumerate(zip(perm, signs)):
        a[i, j] = s * zooms[j]
    a[3, 3] = 1
    a[:3, 3] = [10, -20, 5]
    return a


def _header_bytes(img):
    bio = io.BytesIO()
    file_map = nib.Nifti1Image.make_file_map({"image": bio, "header": bio})
    img.to_file_map(file_map)
    return bio.getvalue()[:348]


@pytest.mark.parametrize("perm,signs", list(product(permutations(range(3)), product((1, -1), repeat=3))))
@pytest.mark.parametrize("form", ["sform", "qform"])
def test_orientation_matches_nibabel(perm, signs, form):
    aff = _affine(perm, signs)
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), None)
    if form == "sform":
        img.set_sform(aff, code=1)
        img.set_qform(None, code=0)
    else:
        img.set_qform(aff, code=1)
        img.set_sform(None, code=0)
    md = header_metadata(_header_bytes(img), "x.nii")
    assert md["nifti"]["orientation"]["file"] == "".join(nib.aff2axcodes(img.affine))
    assert md["nifti"]["coordinate_space"] == "Scanner"


def test_fields():
    img = nib.Nifti1Image(np.zeros((4, 5, 6, 3), np.int16), np.diag([1, 1, 1, 1]))
    h = img.header
    h.set_sform(np.diag([1, 1, 1, 1]), code=4)
    h["descrip"] = b"T1 MPRAGE"
    h["aux_file"] = b"lut.txt"
    h.set_intent("label")
    h.set_xyzt_units("mm", "sec")
    h["pixdim"][4] = 2.5
    h["cal_min"], h["cal_max"] = 0, 1200
    h.set_slope_inter(2.0, -5.0)
    md = header_metadata(_header_bytes(img), "brain.nii.gz")
    assert md["source"] == {"file_name": "brain.nii.gz", "data_type": "int16",
                            "scaling": {"slope": 2, "intercept": -5}}
    n = md["nifti"]
    assert n["coordinate_space"] == "MNI 152"
    assert n["orientation"] == {"file": "RAS", "output": "RAS"}
    assert n["description"] == "T1 MPRAGE"
    assert n["aux_file"] == "lut.txt"
    assert n["intent"] == "Labels"
    assert n["time"] == {"points": 3, "output": "mean over time", "step": {"value": 2.5, "unit": "s"}}
    assert n["display_range"] == [0, 1200]


def test_empty_header_gives_only_type():
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), None)
    img.set_qform(None, code=0)
    img.set_sform(None, code=0)
    md = header_metadata(_header_bytes(img), "a.nii")
    # No unit and pixdim 1 1 1 as well, so the voxel size is marked missing
    assert md == {"source": {"file_name": "a.nii", "data_type": "uint8", "voxel_size": "not in file"}}


def test_gz_on_disk_and_range_prefix(tmp_path):
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), np.diag([-1, -1, 1, 1]))
    p = str(tmp_path / "v.nii.gz")
    nib.save(img, p)
    a = header_metadata(read_header_bytes(p), "v.nii.gz")
    b = header_metadata(decompress_prefix(open(p, "rb").read(4096)), "v.nii.gz")
    assert a == b and a["nifti"]["orientation"]["file"] == "LPS"


def test_not_nifti():
    assert header_metadata(b"\0" * 348, "x") == {"source": {"file_name": "x"}}


def test_voxel_size_not_in_header_is_marked():
    # No spatial unit and pixdim 1 1 1: nothing says how big a voxel is
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), np.eye(4))
    img.header.set_xyzt_units(0, 0)
    img.header.set_zooms((1, 1, 1))
    assert header_metadata(_header_bytes(img), "x.nii")["source"]["voxel_size"] == "not in file"


@pytest.mark.parametrize("unit,zooms", [("mm", (1, 1, 1)), (0, (0.009, 0.009, 0.009)), ("micron", (9, 9, 9))])
def test_voxel_size_in_header_is_not_marked(unit, zooms):
    # A unit, or a pixdim other than 1, is a size (an unknown unit means mm in NIfTI)
    img = nib.Nifti1Image(np.zeros((4, 5, 6), np.uint8), np.diag([*zooms, 1]))
    img.header.set_xyzt_units(unit, 0)
    img.header.set_zooms(zooms)
    assert "voxel_size" not in header_metadata(_header_bytes(img), "x.nii")["source"]
