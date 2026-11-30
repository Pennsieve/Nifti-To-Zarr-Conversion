# NIfTI to OME-Zarr

Converts NIfTI (`.nii`, `.nii.gz`) files to [OME-Zarr](https://ngff.openmicroscopy.org/) (Zarr v3) with dynamic multiscale pyramids. Designed to run as a Pennsieve workflow processor in both Lambda and ECS modes.

## How it works

1. Loads each NIfTI file and reorients to canonical RAS+
2. Streams voxel data to Zarr v3 in chunks to keep memory usage low
3. Builds a dynamic pyramid (auto-computed from data dimensions)
4. Uses quality downsampling via `downscale_local_mean`
5. Writes OME-Zarr v0.4 multiscale metadata with voxel spacing preserved

## Usage

### Docker Compose (recommended for local dev)

```bash
# Place NIfTI files in ./test_inputs/
make run
```

### Docker

```bash
docker build -t nifti-to-zarr .
docker run \
  -v /path/to/nifti/files:/inputs \
  -v /path/to/output:/outputs \
  nifti-to-zarr
```

### Local

```bash
pip install -r processor/requirements.txt
make local
```

### Make targets

| Target  | Description                          |
|---------|--------------------------------------|
| `build` | Build Docker image                   |
| `run`   | Build and run with docker compose    |
| `clean` | Remove containers, images, outputs   |
| `local` | Run locally without Docker           |

## Configuration

| Environment Variable   | Default    | Description                                      |
|-----------------------|------------|--------------------------------------------------|
| `INPUT_DIR`           | `/inputs`  | Directory containing NIfTI files                 |
| `OUTPUT_DIR`          | `/outputs` | Directory for Zarr output                        |
| `INITIAL_DOWNSAMPLE`  | `1`        | Initial downsample factor (1 = full resolution)  |
| `TILE_SIZE`           | `64`       | Y, Z chunk size                                  |
| `COMPRESSION`         | `zstd`     | Blosc compression algorithm                      |
| `COMPRESSION_LEVEL`   | `5`        | Blosc compression level                          |
| `MAX_LEVELS`          | `0`        | Max pyramid levels (0 = auto)                    |
| `MIN_DIMENSION`       | `64`       | Stop pyramid when smallest dim <= this           |
| `CHUNK_SLICES`        | `32`       | Number of slices per streaming batch             |
| `MAX_WORKERS`         | `8`        | Thread pool size for parallel chunk writes       |

Defaults can be overridden via `dev.env` or `dev.env.local` (gitignored).

## Output

For each input file (e.g. `brain.nii.gz`), produces `brain.zarr/` (Zarr v3 directory store):

```
brain.zarr/
├── zarr.json         # Zarr v3 group metadata + OME multiscale attrs
├── 0/                # Full resolution (or initial downsample)
├── 1/                # 2x downsampled
├── 2/                # 4x downsampled
└── ...               # Additional levels as needed
```

Pyramid levels are computed automatically based on data dimensions and `MIN_DIMENSION`.

## Lambda Support

The processor supports AWS Lambda via `awslambdaric`. The `entrypoint.sh` detects `$AWS_LAMBDA_RUNTIME_API` and routes to the Lambda handler, which accepts camelCase event keys (e.g. `tileSize`, `compressionLevel`).

## Dependencies

- Python 3.12
- nibabel
- numpy
- zarr 3.x
- scikit-image
- awslambdaric

## Fixing outputs made by older versions

`scripts/patch_zarr_units.py` updates the root `zarr.json` of OME-Zarr assets this
converter has already made, so they match what the current version writes. Image
chunks are never touched. Per asset it:

- **Fixes the axis unit** of outputs from before the nifti-units fix, which were
  always labeled millimeter even when the header said micron or meter. With
  `--voxel-from-filename`, headers with no voxel size at all take it from the
  file name (e.g. `…_9um_…`).
- **Adds the `pennsieve` block** (v2.0.5+): converter name, source file name and
  on-disk data type (outputs are stored as float32), value scaling, and what the
  NIfTI header says (coordinate space, orientation in the file, description,
  intent, time points), which the viewer's side panel shows. It also replaces the
  image name, which older versions set to the converter's temporary work path,
  with the file name. A `patched` entry records the date and what changed.

The header is read from the source file with an HTTP range request (64 KB; the
volume isn't downloaded). Assets that are already up to date, or weren't made by
this converter, are skipped, so it's safe to run on a mixed list and to run again.

Requirements: Python 3.10+, standard library for a dry run; `boto3` for `--apply`.

```bash
export PENNSIEVE_API_KEY=...  PENNSIEVE_API_SECRET=...   # renews its own session
# packages.txt: "N:package:... N:dataset:..." per line, or a run list with a
# "# DATASET_ID=N:dataset:..." header and one package ID per line

python scripts/patch_zarr_units.py packages.txt                 # dry run: reports, writes nothing
python scripts/patch_zarr_units.py packages.txt --apply --main-bucket <platform storage bucket>
```

`--apply` needs AWS credentials that can read and write the asset buckets. Assets
under a `b11f440c/` CloudFront prefix are in `prd-sparc-storage-use1`; the others
are in the platform's main storage bucket, given with `--main-bucket`. Before each
write the script checks the S3 object still matches what CloudFront served, and
saves the original to `--backup-dir` (default `zarr_units_backups/`), so a write
can be undone by copying that file back.

Afterwards, invalidate the CloudFront paths listed in
`cloudfront_invalidation_paths.txt` on the assets distribution, or viewers keep
the cached version until it expires. `--no-metadata` fixes units only.
