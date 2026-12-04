# Whole-brain neurite inference

The original whole-brain inference runner is restored at
`inference/inference_axonseg_hmonly_whole_brain.py`. Run it as a module from the
repository root:

```bash
python -m inference.inference_axonseg_hmonly_whole_brain --help
```

It loads `models_mae_axon_hm_multidata.py`, the same heatmap/instance model used
by neurite finetuning and `test_axonseg_multidata_wholev.py`. The historical
`hmonly` filename describes the exported predictions: this pipeline uses the
model's `pred_hm` output to produce neurite probability heatmaps. Model weights
load strictly using the architecture supplied through `--model_arch`.

The runner accepts a single-channel precomputed volume or a 3D TIFF volume.
Dimensions for patches, overlap, and saved chunks use **Z Y X** order. The
standard neurite model uses `--input_size 32 256 256`. With `--local_normalize`,
each input patch is normalized using its 1st and 99th percentiles, as in the
original whole-brain runner.

## Run inference

The reference launcher uses the shared lab image/checkpoint roots:

```bash
bash draft/inference_scripts/infer_neuriteseg.sh
```

Review its paths and adapt them for your own data and output directory. It
defaults to two GPUs and the original pretrained SegNetData0129 checkpoint.
Environment variables can override `DATA_PATH`, `CHECKPOINT`, `OUT_DIR`,
`CUDA_VISIBLE_DEVICES`, and `NPROC_PER_NODE`.

Real XG08 multichannel runs are under [draft/experiments](draft/experiments/README.md),
with separate 488/561/640 launchers. Each is a direct sequence of copy, inference,
conversion, and cleanup commands using `/data` and `/mnt/ssd4T_202609`.
Results are copied to the shared filesystem before local cleanup.
For existing filesystem precomputed inputs, use the commented copy-and-rebase
alternative in place of raw TIFF preparation.

A direct single-GPU invocation, with paths replaced for your experiment:

```bash
CUDA_VISIBLE_DEVICES=0 python -m inference.inference_axonseg_hmonly_whole_brain \
  --data_path /path/to/single_channel_volume \
  --model_arch mae_vit_base_patch16_1c_32 \
  --model my_neurite_run --checkpoint /path/to/checkpoint-399.pth \
  --input_size 32 256 256 --overlap 4 16 16 \
  --saving_size 512 512 512 --local_normalize \
  --batch_size 1 --hm_threshold 0.5 \
  --out_dir /path/to/my_inference_output
```

For multiple GPUs, replace `python -m` with
`torchrun --standalone --nproc_per_node=2 -m` and select the visible GPUs.
The default `--schedule_mode static` assigns separate chunks to each rank;
`--schedule_mode dynamic` lets ranks claim unfinished chunks through shared
files. All ranks must use the same output directory on a shared filesystem.

`--overlap` supplies context on **each side** of an inference patch. The written
interior has size `input_size - 2 * overlap`. This convention differs from the
evaluation launcher's overlap setting. `--hm_threshold` controls positive-voxel
counts and preview masks; the saved heatmaps retain probabilities.

## Outputs and resuming

Under `--out_dir`, the runner writes:

- `heatmap/z<z>_y<y>_x<x>.tif`: probability chunks stored as uint8, scaled 0–255.
- `pred_mip/*.png`: raw-image and thresholded-prediction projection previews.
- `log_*.json`: volume dimensions, chunk coordinates, positive counts, timing,
  and resume state. Distributed runs also write rank-specific logs; dynamic
  scheduling adds a work directory with claim/completion files.

To continue an interrupted run, repeat the same inference command with the
same output directory and `--resume_from log_<timestamp>.json`. The log name
can be relative to `--out_dir` or an absolute path. Preserve the rank count for
static distributed resumes. Reuse an output directory only for the same volume
and checkpoint; create a new directory for a different experiment. A completed
run is detected from its logs and can proceed to z-stack assembly automatically.

## Assemble or export predictions

These modes process saved chunks without loading a model checkpoint:

```bash
python -m inference.inference_axonseg_hmonly_whole_brain \
  --mode zstack --out_dir /path/to/my_inference_output

python -m inference.inference_axonseg_hmonly_whole_brain \
  --mode ims --out_dir /path/to/my_inference_output \
  --voxel_size 0.3 0.3 1.0
```

Z-stack assembly writes `zstack/im_Z_<z>.tiff` as float32 probabilities. Add
`--zstack_dtype uint16` for values scaled to 0–100 under `zstack_u16/`.
Imaris export writes `prediction.ims`, also scaled to 0–100; `--voxel_size` uses
**X Y Z** order in microns. Its `h5py` dependency is included in `requirements.txt`.

Other retained modes are `zstack-review` (repair missing or invalid slices),
`heatmap_counts` (tile densities), `heatmap_density` (sliding-window densities),
`pretif2zstack` (raw-volume TIFF slices), and `merge_channels` (combine TIFF
slice directories). See `--help` for their arguments. Preserve the resume logs
alongside chunks so exports recover the original volume boundaries.

## Recovery and verification

Recovered from the original repository's
`inference/inference_axonseg_hmonly_whole_brain.py`. The deleted heatmap-only
architecture and unrelated cell inference scripts remain excluded. Unused
metrics and visualization helpers were omitted; tiling, normalization,
scheduling, and export routines were retained. Small saved chunks are explicitly
written as grayscale TIFF pages to keep them compatible with z-stack assembly.

Synthetic CPU tests cover model selection, chunk boundaries, resume handling,
z-stack assembly, Imaris export, and dynamic chunk claiming:

```bash
MPLBACKEND=Agg python -B -m unittest discover -s tests -v
```

Production volumes, production checkpoints, and multi-GPU inference have not
been run during recovery. Training models, losses, and data manifests are unchanged.
