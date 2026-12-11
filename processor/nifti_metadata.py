"""
Metadata from a NIfTI-1 header, for the "pennsieve" block of the OME-Zarr root
attributes, where the image viewer's side panel reads it.

Standard library only, so scripts/patch_zarr_units.py can use it on a header read
with an HTTP range request (no nibabel, no download of the volume).

NIfTI headers carry little beyond geometry, and most of what they do carry is
written here when it's set:
  source:  file name, on-disk data type (the converter stores float32), value
           scaling (scl_slope/scl_inter) when it isn't the identity, and
           voxel_size "not in file" when the header has no unit and pixdim 1 1 1
  nifti:   coordinate space (sform/qform code: scanner, aligned, Talairach,
           MNI 152...), orientation in the file (the converter reorients to RAS),
           description and aux_file text, intent (e.g. labels), time points and step
           for 4D (the converter shows their mean),
           and the intended display range (cal_min/cal_max)
Fields that are empty or zero are left out. NIfTI-2 headers give only the file name.
"""

import gzip
import math
import struct

ATTR_KEY = "pennsieve"

DATA_TYPES = {
    2: "uint8", 4: "int16", 8: "int32", 16: "float32", 64: "float64", 256: "int8",
    512: "uint16", 768: "uint32", 1024: "int64", 1280: "uint64", 128: "rgb24", 2304: "rgba32",
    32: "complex64", 1792: "complex128",
}
XFORM_SPACES = {1: "Scanner", 2: "Aligned to another scan", 3: "Talairach", 4: "MNI 152", 5: "Template"}
INTENTS = {  # nifti1.h NIFTI_INTENT_* codes
    2: "Correlation", 3: "t statistic", 4: "F statistic", 5: "z score",
    1001: "Estimate", 1002: "Labels", 1003: "NeuroName labels", 1004: "Matrix",
    1005: "Symmetric matrix", 1006: "Displacement vector", 1007: "Vector", 1008: "Point set",
    1009: "Triangle", 1010: "Quaternion", 1011: "Dimensionless",
    2001: "Time series", 2002: "Node index", 2003: "RGB vector", 2004: "RGBA vector", 2005: "Shape",
}
TIME_UNITS = {8: "s", 16: "ms", 24: "µs"}
# source.voxel_size when the header has no physical voxel size (the viewer reads it)
VOXEL_SIZE_MISSING = "not in file"


def voxel_size_in_header(xyzt_units, pixdim):
    """False when the header records no voxel size: no spatial unit and pixdim 1 1 1.

    pixdim defaults to 1, so with the unit unknown too, nothing says how big a voxel is.
    patch_zarr_units.py uses the same test.
    """
    no_unit = (xyzt_units & 7) == 0
    ones = all(abs(float(p) - 1.0) <= 1e-5 for p in pixdim[1:4])
    return not (no_unit and ones)


def read_header_bytes(path):
    """The first 348 bytes of a .nii or .nii.gz on disk (the NIfTI-1 header)."""
    opener = gzip.open if path.lower().endswith(".gz") else open
    with opener(path, "rb") as f:
        return f.read(348)


def decompress_prefix(raw):
    """Header bytes from the first bytes of a file, gzipped or not (for range reads)."""
    if raw[:2] == b"\x1f\x8b":
        import zlib
        return zlib.decompressobj(31).decompress(raw)
    return raw


def _text(b):
    s = b.split(b"\0", 1)[0].decode("latin-1").strip()
    return s or None


def _axcodes(m):
    """Orientation letters (e.g. 'LPS') from the 3x3 voxel-to-world matrix, RAS+ world."""
    codes = ""
    used = set()
    for j in range(3):
        col = [m[i][j] for i in range(3)]
        order = sorted(range(3), key=lambda i: -abs(col[i]))
        i = next((k for k in order if k not in used), order[0])
        used.add(i)
        if col[i] == 0:
            return None
        codes += ("R", "A", "S")[i] if col[i] > 0 else ("L", "P", "I")[i]
    return codes


def _quatern_matrix(b, c, d, qfac):
    a = math.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
    r = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
         [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
         [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c]]
    for i in range(3):
        r[i][2] *= qfac
    return r


def _num(v):
    r = round(float(v), 6)
    return int(r) if r == int(r) else r


def header_metadata(hdr, file_name=None):
    """{"source": {...}, "nifti": {...}} from NIfTI header bytes ("nifti" may be absent)."""
    source = {"file_name": file_name} if file_name else {}
    out = {"source": source}
    if len(hdr) < 348:
        return out
    if struct.unpack("<i", hdr[:4])[0] == 348:
        e = "<"
    elif struct.unpack(">i", hdr[:4])[0] == 348:
        e = ">"
    else:
        return out  # NIfTI-2 or not NIfTI

    dim = struct.unpack(e + "8h", hdr[40:56])
    intent_code, datatype = struct.unpack(e + "hh", hdr[68:72])
    pixdim = struct.unpack(e + "8f", hdr[76:108])
    slope, inter = struct.unpack(e + "ff", hdr[112:120])
    xyzt = hdr[123]
    cal_max, cal_min = struct.unpack(e + "ff", hdr[124:132])
    qform_code, sform_code = struct.unpack(e + "hh", hdr[252:256])
    qb, qc, qd = struct.unpack(e + "3f", hdr[256:268])
    srow = [struct.unpack(e + "4f", hdr[o:o + 16]) for o in (280, 296, 312)]

    if datatype in DATA_TYPES:
        source["data_type"] = DATA_TYPES[datatype]
    if not voxel_size_in_header(xyzt, pixdim):
        # The converter still writes a scale (1 per voxel, labeled millimeter, the
        # NIfTI default); this tells the viewer it's a placeholder, not a measurement.
        source["voxel_size"] = VOXEL_SIZE_MISSING
    # slope 0 means "no scaling" in NIfTI; 1 and 0 is the identity
    if math.isfinite(slope) and slope != 0.0 and (slope != 1.0 or (math.isfinite(inter) and inter != 0.0)):
        source["scaling"] = {"slope": _num(slope), "intercept": _num(inter)}

    nifti = {}
    if sform_code > 0:
        nifti["coordinate_space"] = XFORM_SPACES.get(sform_code, f"code {sform_code}")
        m = [list(r[:3]) for r in srow]
    elif qform_code > 0:
        nifti["coordinate_space"] = XFORM_SPACES.get(qform_code, f"code {qform_code}")
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        r = _quatern_matrix(qb, qc, qd, qfac)
        m = [[r[i][j] * (pixdim[j + 1] or 1.0) for j in range(3)] for i in range(3)]
    else:
        m = None
    codes = _axcodes(m) if m else None
    if codes:
        # The converter reorients to the closest canonical (RAS) orientation
        nifti["orientation"] = {"file": codes, "output": "RAS"}

    descrip, aux = _text(hdr[148:228]), _text(hdr[228:252])
    if descrip:
        nifti["description"] = descrip
    if aux:
        nifti["aux_file"] = aux
    intent_name = _text(hdr[328:344])
    if intent_code or intent_name:
        nifti["intent"] = intent_name or INTENTS.get(intent_code, f"code {intent_code}")
    if dim[0] >= 4 and dim[4] > 1:
        # The converter averages a 4D volume over time; this records what the file had
        time = {"points": int(dim[4]), "output": "mean over time"}
        if pixdim[4] > 0:
            time["step"] = {"value": _num(pixdim[4]), "unit": TIME_UNITS.get(xyzt & 0x38, "unknown")}
        nifti["time"] = time
    if math.isfinite(cal_min) and math.isfinite(cal_max) and cal_max > cal_min:
        nifti["display_range"] = [_num(cal_min), _num(cal_max)]
    if nifti:
        out["nifti"] = nifti
    return out
