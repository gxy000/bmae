# XG08 left: neurite segmentation

One Bash script per stitched channel, following the direct command style of
the original `inference/run_inference_9x_dbh.sh`:

| Channel | Script | Input under the dataset folder |
| --- | --- | --- |
| 488 | [neuriteseg_xg08_left_488.sh](neuriteseg_xg08_left_488.sh) | `Ex_488_Em_488F_stitched` |
| 561 | [neuriteseg_xg08_left_561.sh](neuriteseg_xg08_left_561.sh) | `Ex_561_Em_561F_stitched` |
| 640 | [neuriteseg_xg08_left_640.sh](neuriteseg_xg08_left_640.sh) | `Ex_640_Em_640F_stitched` |

Dataset folder:
`/media/hddshare/general/Lorenzo/XG/multichannel/20260923_16_45_40_xg_08_left_001_Destripe_DONE`.

## Commands and storage

Paths and checkpoint are plain variables at the top of each script. Commands run
from top to bottom:

1. Copy stitched TIFFs to `/data`, convert to raw precomputed on
   `/mnt/ssd4T_202609`, save a filesystem copy, and remove local TIFFs.
2. Run two-GPU inference from SSD2 to SSD1. Save heatmaps, previews, and logs
   on the filesystem, then remove local raw precomputed.
3. Assemble and review prediction TIFFs on SSD2. Copy them to the filesystem,
   then remove the local heatmap chunks.
4. Convert prediction TIFFs to precomputed on SSD1. Copy and rebase the result
   on the filesystem, then remove the remaining local intermediates.

Each copy precedes its corresponding cleanup; `set -euo pipefail` stops the
script when a copy or model command fails. BlockFS copies use
`find ... -name "precomputed.blockfs" -exec blockfs-rebase {} \;`.
The original stitched input folders are kept.

If raw precomputed already exists on the filesystem, comment out step 1
(including its copy-back and cleanup commands) and use the commented
copy-and-rebase alternative. Edit that source path as needed.

Results are saved under
`/media/hddshare/general/mae_brain/brain-mae/experiments/<sample>/pretrain0129_hm015_min300/<channel>/`:
`raw_precomputed/` and `prediction_by_25xmodel/`, including heatmaps, logs,
`zstack_u16/`, and `zstack_u16_pretif/`.

## Run in tmux

Activate the project environment, review the script, and run one channel at a time:

```bash
bash draft/experiments/neuriteseg_xg08_left_488.sh
bash draft/experiments/neuriteseg_xg08_left_561.sh
bash draft/experiments/neuriteseg_xg08_left_640.sh
```

To continue an interrupted experiment, run the remaining commands or comment out
completed blocks. For interrupted inference, add `--resume_from log_YYYYMMDDHHMM.json`
using its saved log filename and keep the same GPU count.

The model settings match the DBH launcher: SegNetData0129 checkpoint, batch size
32, patch size `32 256 256`, overlap `4 16 16`, local normalization, heatmap
threshold 0.15, and minimum intensity 300. Precomputed exports use the acquisition
voxel size `0.712,0.712,1` microns in XYZ order. Raw filenames use numeric
coordinates, so their TIFF glob is `*.tif*`.

These scripts have been checked without running the real experiments.
