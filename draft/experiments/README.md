# XG08 left: neurite segmentation on three channels

These are real experiment launchers for
`20260923_16_45_40_xg_08_left_001_Destripe_DONE`, using the stitched volumes under
`/media/hddshare/general/Lorenzo/XG/multichannel/`. The original TIFF folders are
read only. Each launcher is self-contained:

| Channel | Bash file | Stitched input folder |
| --- | --- | --- |
| 488 | `neuriteseg_xg08_left_488.sh` | `Ex_488_Em_488F_stitched` |
| 561 | `neuriteseg_xg08_left_561.sh` | `Ex_561_Em_561F_stitched` |
| 640 | `neuriteseg_xg08_left_640.sh` | `Ex_640_Em_640F_stitched` |

Use the full stitched folders. The acquisition tiles, MIP folders, and MIDDLE
folders are separate products. The TIFF filenames in these stitched folders
use numeric coordinates, so raw conversion uses `*.tif*`, rather than `Z_*`.

## Storage sequence

The scripts use `/data` as SSD1 and `/mnt/ssd4T_202609` as SSD2, matching the
original DBH workflow. They copy each completed intermediate to the shared
filesystem before freeing its local space:

| Stage | SSD1: `/data` | SSD2: `/mnt/ssd4T_202609` | Persistent filesystem copy |
| --- | --- | --- | --- |
| `prepare` | Downloaded stitched TIFFs; removed after raw preparation succeeds | Raw precomputed volume | Raw precomputed volume, or a reference to an existing filesystem volume |
| `infer` | Heatmap chunks, previews, and resume logs | Raw precomputed input; removed after inference is archived | Heatmap chunks, previews, and logs |
| `zstack` | Heatmap chunks; removed after the z-stack is archived | Prediction TIFF slices, uint16 scaled 0–100 | Prediction TIFF slices |
| `precompute` | Prediction precomputed volume; removed after archival/rebase | Prediction TIFF slices; removed after archival | Prediction precomputed volume |

`prepare` reuses `DATASET_ROOT/<channel>_precomputed` when its `info` file exists.
Set `RAW_PRECOMPUTED_SOURCE` to use another existing filesystem precomputed
volume. Otherwise, it stages the stitched TIFFs on SSD1, converts them on SSD2,
archives the result, rebases that copy, and frees the staged TIFFs.

Each transfer to the filesystem must succeed and pass a missing-file/file-size
check before cleanup. BlockFS indexes are rebased after copying a precomputed
volume to a new location. Cleanup is restricted to the five intermediate
folders belonging to this channel and run; other SSD contents are untouched.

## Run in tmux

Activate the project environment and review the variables at the top of each
script. Finish all four stages for one channel before starting another; a shared
local lock also prevents concurrent channel jobs from filling the same SSD pair.

```bash
bash draft/experiments/neuriteseg_xg08_left_488.sh
bash draft/experiments/neuriteseg_xg08_left_561.sh
bash draft/experiments/neuriteseg_xg08_left_640.sh
```

The default argument is `all`. To run or restart a particular stage:

```bash
bash draft/experiments/neuriteseg_xg08_left_488.sh prepare
bash draft/experiments/neuriteseg_xg08_left_488.sh infer
bash draft/experiments/neuriteseg_xg08_left_488.sh zstack
bash draft/experiments/neuriteseg_xg08_left_488.sh precompute
```

Completion markers live in the filesystem run directory. Repeating a completed
stage skips its computation. Interrupted inference retains its local rank logs
and resumes from the newest global log. If a transfer fails, the local
intermediate stays available; retry the same stage. Keep the GPU/rank count
consistent when resuming inference.

The default persistent run directory is:

```text
/media/hddshare/general/mae_brain/brain-mae/experiments/
  20260923_16_45_40_xg_08_left_001_Destripe_DONE/
    pretrain0129_hm015_min300/<channel>/
      raw_source.txt
      raw_precomputed/                 # only when prepared by this run
      prediction_by_25xmodel/
        heatmap/  pred_mip/  log_*.json
        zstack_u16/
        zstack_u16_pretif/
```

## Settings

The launchers use the original DBH inference settings: the pretrained
SegNetData0129 checkpoint, `mae_vit_base_patch16_1c_32`, patch size `32 256 256`,
context overlap `4 16 16`, dynamic scheduling, batch size 32, local percentile
normalization, heatmap threshold 0.15, and minimum raw intensity 300. The raw
acquisition metadata specifies `0.712,0.712,1` microns in X/Y/Z order for
precomputed exports.

Editable environment overrides include `CHECKPOINT`, `SSD1_ROOT`, `SSD2_ROOT`,
`FS_ROOT`, `RUN_NAME`, `DATASET_ROOT`, `TIFF_SOURCE`, `RAW_PRECOMPUTED_SOURCE`,
`CUDA_VISIBLE_DEVICES`, `NPROC_PER_NODE`, `BATCH_SIZE`, `N_CORES`, and `VOXEL_SIZE`.
For one GPU, set `NPROC_PER_NODE=1`; the script then uses Python directly.
Choose a fresh `RUN_NAME` when changing the checkpoint or scientific settings.

Free enough space before starting. At inspection on 2026-12-04, SSD2 was full
and SSD1 had about 1.24 TiB free. A stitched slice is 23,588 × 11,174 uint16;
the complete prediction z-stack can occupy several TiB. The scripts show
`df -h` and stop on a failed command; they do not remove other experiments to
make room. Supply the shared checkpoint or override `CHECKPOINT` with its
actual location before `all` or `infer`.

The real experiments have not been executed during script preparation. Tests
use tiny temporary files and fake model/conversion commands to check the
staging, backup, and cleanup sequence.
