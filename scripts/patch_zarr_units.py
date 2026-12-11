#!/usr/bin/env python3
"""
Fix the axis units (and, optionally, missing voxel sizes) in OME-Zarr assets
made by the NIfTI converter.

1. Units (always): before the nifti-units fix every asset was labeled
   "millimeter". The scale values are the header's voxel sizes in the header's
   own unit, so when the header says micron or meter only the unit label is
   wrong. This rewrites the label; the numbers and the image data stay.

2. Missing voxel size (opt-in, --voxel-from-filename): some headers carry no
   voxel size at all (pixdim 1, unit unknown), so the asset says 1 mm voxels.
   When the file name states the size (e.g. "B796_C3L_9um_0000.nii.gz"), this
   sets the scale from it: 9 um -> 0.009 mm per voxel at level 0, doubling per
   level.

3. Metadata (always, unless --no-metadata): the "pennsieve" block the converter
   writes since v2.0.5 (see processor/nifti_metadata.py): converter name, source
   file name and on-disk data type, value scaling, and what the NIfTI header says
   (coordinate space, orientation in the file, description, intent, time points),
   where the viewer's side panel reads it. It also replaces the image name, which
   older versions set to the converter's temporary work path, with the file name.
   A "patched" entry records the date and what changed.

Only the root zarr.json is rewritten. Reads go through the Pennsieve API, so a
dry run needs only Pennsieve credentials; --apply writes with boto3 and needs S3
write access.

Usage:
  export PENNSIEVE_API_KEY=... PENNSIEVE_API_SECRET=...   # renews its session itself
  # (or export PENNSIEVE_SESSION_TOKEN=..., which expires after about an hour)
  python patch_zarr_units.py packages.txt [--voxel-from-filename]
  python patch_zarr_units.py packages.txt [--voxel-from-filename] --apply --main-bucket <bucket>

packages.txt: "N:package:... N:dataset:..." per line, or a run list with a
"# DATASET_ID=N:dataset:..." header and one package ID per line. Packages without
a NIfTI source are skipped, so a list of all image packages works.
"""

import argparse
import datetime
import json
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

# The converter's header reader (standard library only), so both write the same block
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from processor.nifti_metadata import ATTR_KEY, VOXEL_SIZE_MISSING, decompress_prefix, header_metadata  # noqa: E402
from processor.version import NAME as CONVERTER_NAME  # noqa: E402

API = os.environ.get("PENNSIEVE_API_HOST", "https://api.pennsieve.io")
API2 = os.environ.get("PENNSIEVE_API2_HOST", "https://api2.pennsieve.io")
CLIENT = "Nifti-To-Zarr-Conversion/scripts/patch_zarr_units.py"
PREFIX_BUCKETS = {"b11f440c": "prd-sparc-storage-use1"}
# The assets distribution's S3 origins all have this origin path, so a CloudFront
# path /b11f440c/O367/D3405/... is the S3 key viewer-assets/O367/D3405/...
ORIGIN_PATH = "viewer-assets"
NIFTI_UNITS = {1: "meter", 2: "millimeter", 3: "micrometer"}  # xyzt_units & 7; 0 = unknown
TO_MM = {"meter": 1000.0, "millimeter": 1.0, "micrometer": 0.001}
MARKER = "units_patch"


_session = {"token": None, "at": 0.0}


def _login():
    """Session token from PENNSIEVE_API_KEY/SECRET via Pennsieve's Cognito pool."""
    pool = json.load(urllib.request.urlopen(f"{API}/authentication/cognito-config", timeout=60))["tokenPool"]
    body = json.dumps({"AuthFlow": "USER_PASSWORD_AUTH", "ClientId": pool["appClientId"],
                       "AuthParameters": {"USERNAME": os.environ["PENNSIEVE_API_KEY"],
                                          "PASSWORD": os.environ["PENNSIEVE_API_SECRET"]}}).encode()
    req = urllib.request.Request(f"https://cognito-idp.{pool['region']}.amazonaws.com/", data=body, headers={
        "Content-Type": "application/x-amz-json-1.1",
        "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth"})
    return json.load(urllib.request.urlopen(req, timeout=60))["AuthenticationResult"]["AccessToken"]


def _token(refresh=False):
    """API key/secret (renewed every 45 min, or on refresh) or a fixed PENNSIEVE_SESSION_TOKEN."""
    if os.environ.get("PENNSIEVE_API_KEY") and os.environ.get("PENNSIEVE_API_SECRET"):
        if refresh or not _session["token"] or time.time() - _session["at"] > 45 * 60:
            _session["token"], _session["at"] = _login(), time.time()
        return _session["token"]
    t = os.environ.get("PENNSIEVE_SESSION_TOKEN")
    if not t:
        sys.exit("Set PENNSIEVE_API_KEY and PENNSIEVE_API_SECRET (or PENNSIEVE_SESSION_TOKEN)")
    return t


def api_get(url):
    for attempt in (0, 1):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {_token(refresh=attempt == 1)}"})
        try:
            return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            # An expired session shows up as 401 (or 403 on api2); log in again once
            if e.code in (401, 403) and attempt == 0 and os.environ.get("PENNSIEVE_API_KEY"):
                continue
            raise


def api_post(url, body):
    """POST JSON with the session token; renews the session once on 401/403, like api_get."""
    data = json.dumps(body).encode()
    for attempt in (0, 1):
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": f"Bearer {_token(refresh=attempt == 1)}",
            "Content-Type": "application/json",
            "X-Pennsieve-Client": CLIENT})
        try:
            return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and attempt == 0 and os.environ.get("PENNSIEVE_API_KEY"):
                continue
            raise


def file_url(pkg, ds):
    """Signed link to a package's source file, from the download service.

    GET /packages/{id}/files/{file} was retired (410); a package is one file, and
    purpose "view" keeps these header reads out of the download counts.
    """
    return api_post(f"{API2}/downloads/files/url?dataset_id={urllib.parse.quote(ds)}",
                    {"packageId": pkg, "purpose": "view"})["url"]


def http_get(url, rng=None):
    headers = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read()


class NotNifti(Exception):
    """The package has no NIfTI source, so this converter didn't make its assets."""


def nifti_header(pkg, ds):
    """(filename, pixdim[1:4], unit name or None, header bytes) from the source file's header."""
    srcs = [s["content"] for s in api_get(f"{API}/packages/{pkg}/sources")
            if s["content"].get("filename", "").lower().endswith((".nii", ".nii.gz"))]
    if not srcs:
        raise NotNifti("no NIfTI source file (not a NIfTI package)")
    if len(srcs) != 1:
        raise ValueError(f"{len(srcs)} NIfTI source files")
    url = file_url(pkg, ds)
    b = decompress_prefix(http_get(url, (0, 65535)))
    if struct.unpack("<i", b[:4])[0] == 348:
        e = "<"
    elif struct.unpack(">i", b[:4])[0] == 348:
        e = ">"
    else:
        raise ValueError("not a NIfTI-1 header")
    pixdim = struct.unpack(e + "8f", b[76:108])[1:4]
    return srcs[0]["filename"], [float(v) for v in pixdim], NIFTI_UNITS.get(b[123] & 7), b[:348]


def close(a, b):
    return abs(a - b) <= 1e-5 * max(1.0, abs(a), abs(b))


def plan(attrs, filename, pixdim, header_unit, from_filename):
    """Return (new_attrs or None, note, voxel size in µm taken from the file name or None)."""
    ms = (attrs.get("multiscales") or [None])[0]
    if not ms:
        return None, "no multiscales", None
    if ms.get("type") != "downscale_local_mean" or [a["name"] for a in ms["axes"]] != ["x", "y", "z"]:
        return None, "not written by the NIfTI converter", None
    if ms.get("metadata", {}).get(MARKER):
        return None, "already patched", None
    cur_unit = ms["axes"][0].get("unit")
    scales = [next(t for t in d["coordinateTransformations"] if t["type"] == "scale")["scale"]
              for d in ms["datasets"]]

    # Level-0 scale is the header voxel size (possibly reordered by reorientation,
    # possibly times the initial downsample factor). Check before trusting it.
    ratios = [s / p for s, p in zip(sorted(scales[0]), sorted(pixdim)) if p > 0]
    if len(ratios) != 3 or not all(close(r, ratios[0]) for r in ratios):
        return None, f"level-0 scale {scales[0]} doesn't match header pixdim {pixdim}; check by hand", None

    new_ms = json.loads(json.dumps(ms))
    no_size = header_unit is None and all(close(p, 1.0) for p in pixdim)
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(um|µm|micron)", filename, re.I)
    from_name_um = None

    if header_unit and header_unit != cur_unit:
        for a in new_ms["axes"]:
            a["unit"] = header_unit
        note = f"unit {cur_unit} -> {header_unit} (header unit; scale unchanged)"
    elif no_size and from_filename and m:
        from_name_um = float(m.group(1))
        mm = from_name_um / 1000.0
        for d in new_ms["datasets"]:
            t = next(t for t in d["coordinateTransformations"] if t["type"] == "scale")
            t["scale"] = [v * mm for v in t["scale"]]  # v is the pixel shrink factor here
        for a in new_ms["axes"]:
            a["unit"] = "millimeter"
        note = f"no voxel size in header; {m.group(1)} um from file name -> level 0 {[round(v * mm, 6) for v in scales[0]]} mm"
    elif no_size:
        hint = f" (file name says {m.group(0)}; use --voxel-from-filename)" if m else ""
        return None, f"header has no voxel size, asset says 1 {cur_unit}{hint}", None
    else:
        return None, f"correct ({cur_unit}, voxel {pixdim})", None

    new_ms.setdefault("metadata", {})[MARKER] = f"{note} ({datetime.date.today().isoformat()})"
    out = dict(attrs)
    out["multiscales"] = [new_ms] + attrs["multiscales"][1:]
    return out, note, from_name_um


def is_converter_asset(attrs):
    ms = (attrs.get("multiscales") or [None])[0]
    return bool(ms) and ms.get("type") == "downscale_local_mean" and \
        [a["name"] for a in ms.get("axes", [])] == ["x", "y", "z"]


def with_metadata(attrs, hdr, filename, voxel_um_from_name=None):
    """(attrs with the pennsieve block and image name brought up to date, note), or (None, why not).

    The header metadata marks a header with no voxel size (source.voxel_size "not in file").
    When --voxel-from-filename set one, that is recorded instead (source.voxel_size_um).
    """
    old = dict(attrs.get(ATTR_KEY) or {})
    block = dict(old)
    block.pop("patched", None)
    block.setdefault("converter", {"name": CONVERTER_NAME})  # the version that made it isn't known
    block.update(header_metadata(hdr, filename))
    # A size set from the file name, now or by an earlier run, replaces the "not in file" mark
    earlier = (old.get("source") or {}).get("voxel_size_um")
    if voxel_um_from_name or earlier:
        src = block.setdefault("source", {})
        src.pop("voxel_size", None)
        src["voxel_size_um"] = ({"value": [voxel_um_from_name] * 3, "from": "file name"}
                                if voxel_um_from_name else earlier)
    ms = attrs["multiscales"][0]
    stem = re.sub(r"\.nii(\.gz)?$", "", filename, flags=re.I)
    rename = ms.get("name") != stem and ("/" in str(ms.get("name", "")) or not ms.get("name"))
    if block == {k: v for k, v in old.items() if k != "patched"} and not rename:
        return None, "already present"
    out = dict(attrs)
    out[ATTR_KEY] = block
    if rename:
        out["multiscales"] = [dict(ms, name=stem)] + attrs["multiscales"][1:]
    n = block.get("nifti", {})
    src = block["source"]
    bits = [src.get("data_type"), n.get("coordinate_space"),
            f"orientation {n['orientation']['file']}" if "orientation" in n else None,
            f"{n['time']['points']} time points" if "time" in n else None,
            "name from file" if rename else None,
            "voxel size marked not in file" if src.get("voxel_size") == VOXEL_SIZE_MISSING else None,
            "voxel size recorded as from file name" if "voxel_size_um" in src else None]
    return out, ", ".join(b for b in bits if b)


def read_packages(path):
    out, ds = [], None
    for line in open(path):
        line = line.strip()
        m = re.match(r"#\s*DATASET_ID=(N:dataset:[0-9a-f-]+)", line)
        if m:
            ds = m.group(1)
            continue
        if not line or line.startswith("#"):
            continue
        parts = line.replace(",", " ").replace("\t", " ").split()
        d = next((p for p in parts[1:] if p.startswith("N:dataset:")), ds)
        if not d:
            sys.exit(f"No dataset ID for {parts[0]}")
        out.append((parts[0], d))
    return out


def shared_assets(packages):
    """{asset id: packages} for ome-zarr assets listed under more than one package in
    the list. Such an asset was made from one of those packages' files, but which one
    isn't recorded, so it's left alone rather than given the wrong file name."""
    owners = {}
    for pkg, ds in packages:
        try:
            r = api_get(f"{API2}/packages/assets?package_id={pkg}&dataset_id={ds}")
        except urllib.error.HTTPError:
            continue  # reported in the main pass
        for x in r["assets"]:
            if x["asset_type"] == "ome-zarr":
                owners.setdefault(x["id"], set()).add(pkg)
    return {k: v for k, v in owners.items() if len(v) > 1}


def s3_location(asset_url, main_bucket, origin_path=ORIGIN_PATH):
    path = asset_url.split("://", 1)[1].split("/", 1)[1].strip("/")
    first = path.split("/", 1)[0]
    root = origin_path.strip("/") + "/" if origin_path.strip("/") else ""
    if first in PREFIX_BUCKETS:
        return PREFIX_BUCKETS[first], root + path.split("/", 1)[1]
    if re.fullmatch(r"[0-9a-f]{8}", first):
        raise ValueError(f"unknown CloudFront prefix {first}; add it to PREFIX_BUCKETS")
    if not main_bucket:
        raise ValueError("asset has no CloudFront prefix; pass --main-bucket")
    return main_bucket, root + path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packages")
    ap.add_argument("--voxel-from-filename", action="store_true",
                    help="for headers with no voxel size, take it from an 'NNum' in the file name")
    ap.add_argument("--apply", action="store_true", help="write the patched zarr.json files (default: dry run)")
    ap.add_argument("--main-bucket", help="bucket for assets without a CloudFront prefix")
    ap.add_argument("--origin-path", default=ORIGIN_PATH,
                    help=f"S3 key prefix of the CloudFront origins (default: {ORIGIN_PATH})")
    ap.add_argument("--backup-dir", default="zarr_units_backups")
    ap.add_argument("--invalidations", default="cloudfront_invalidation_paths.txt")
    ap.add_argument("--no-metadata", action="store_true",
                    help="fix units only; don't add the pennsieve metadata block or fix the image name")
    a = ap.parse_args()

    s3 = None
    if a.apply:
        import boto3
        s3 = boto3.client("s3")
        os.makedirs(a.backup_dir, exist_ok=True)

    counts, inval, seen = {}, [], set()
    def bump(k):
        counts[k] = counts.get(k, 0) + 1

    packages = read_packages(a.packages)
    shared = shared_assets(packages)
    for pkg, ds in packages:
        try:
            r = api_get(f"{API2}/packages/assets?package_id={pkg}&dataset_id={ds}")
            c = r["cloudfront"]
            q = f"?Policy={c['policy']}&Signature={c['signature']}&Key-Pair-Id={c['key_pair_id']}"
            zarrs = [x for x in r["assets"] if x["asset_type"] == "ome-zarr" and x["status"] == "ready"
                     and x["id"] not in seen]
            if not zarrs:
                print(f"{pkg}\tSKIP no ready ome-zarr asset"); bump("skip")
                continue
            filename, pixdim, header_unit, hdr = nifti_header(pkg, ds)
        except NotNifti as e:
            print(f"{pkg}\tSKIP {e}"); bump("skip")
            continue
        except Exception as e:
            print(f"{pkg}\tERROR {type(e).__name__}: {e}"); bump("error")
            continue
        for asset in zarrs:
            seen.add(asset["id"])
            tag = f"{pkg}\t{asset['id']}\t{filename}"
            if asset["id"] in shared:
                print(f"{tag}\tSKIP asset shared by {len(shared[asset['id']])} packages; "
                      f"which source file it came from isn't known"); bump("skip")
                continue
            url = asset["asset_url"].rstrip("/") + "/"
            try:
                doc = json.loads(http_get(url + "zarr.json" + q))
                attrs = doc.get("attributes", {})
                units, note, voxel_um = plan(attrs, filename, pixdim, header_unit, a.voxel_from_filename)
                meta, mnote = (None, None)
                if not a.no_metadata and is_converter_asset(attrs):
                    meta, mnote = with_metadata(units or attrs, hdr, filename, voxel_um)
            except Exception as e:
                print(f"{tag}\tERROR {type(e).__name__}: {e}"); bump("error")
                continue
            new_attrs = meta or units
            if new_attrs is None:
                print(f"{tag}\tSKIP units: {note}" + (f"; metadata: {mnote}" if mnote else "")); bump("skip")
                continue
            if meta is not None:
                new_attrs[ATTR_KEY]["patched"] = {
                    "by": "Nifti-To-Zarr-Conversion/scripts/patch_zarr_units.py",
                    "date": datetime.date.today().isoformat(),
                    "changes": (["units"] if units is not None else []) + ["pennsieve metadata"]}
            print(f"{tag}\t{'PATCH' if a.apply else 'WOULD PATCH'}\n"
                  f"\t\tunits: {note if units is not None else 'unchanged (' + note + ')'}\n"
                  + (f"\t\tmetadata: {mnote}\n" if meta is not None else ""), end="")
            if a.apply:
                try:
                    bucket, prefix = s3_location(url, a.main_bucket, a.origin_path)
                    key = prefix.rstrip("/") + "/zarr.json"
                    cur = s3.get_object(Bucket=bucket, Key=key)
                    body = cur["Body"].read()
                    if json.loads(body) != doc:
                        raise ValueError(f"s3://{bucket}/{key} differs from what CloudFront served; not touching it")
                    with open(os.path.join(a.backup_dir, f"{asset['id']}.zarr.json"), "wb") as f:
                        f.write(body)
                    extra = {k: cur[k] for k in ("ContentType", "CacheControl", "ContentEncoding") if cur.get(k)}
                    s3.put_object(Bucket=bucket, Key=key,
                                  Body=json.dumps(dict(doc, attributes=new_attrs), indent=2).encode(), **extra)
                except Exception as e:
                    print(f"{tag}\tERROR writing: {type(e).__name__}: {e}"); bump("error")
                    continue
            inval.append("/" + url.split("://", 1)[1].split("/", 1)[1] + "zarr.json")
            bump("patch")
            if units is not None:
                bump("units")
            if meta is not None:
                bump("metadata")

    with open(a.invalidations, "w") as f:
        f.write("\n".join(inval) + ("\n" if inval else ""))
    print(f"\nSummary: {counts.get('patch', 0)} {'patched' if a.apply else 'to patch'} "
          f"({counts.get('units', 0)} with a unit fix, {counts.get('metadata', 0)} with metadata), "
          f"{counts.get('skip', 0)} skipped, {counts.get('error', 0)} errors")
    if inval:
        print(f"CloudFront paths to invalidate ({len(inval)}): {a.invalidations}"
              + ("" if a.apply else " (dry run: nothing was written)"))


if __name__ == "__main__":
    main()
