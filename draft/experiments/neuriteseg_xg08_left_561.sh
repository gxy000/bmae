#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

CHANNEL="Ex_561_Em_561F"
SAMPLE="20260923_16_45_40_xg_08_left_001_Destripe_DONE"
DATASET_ROOT="/media/hddshare/general/Lorenzo/XG/multichannel/$SAMPLE"
SSD1="/data/mae_brain/experiments/$SAMPLE/pretrain0129_hm015_min300/$CHANNEL"
SSD2="/mnt/ssd4T_202609/mae_brain/experiments/$SAMPLE/pretrain0129_hm015_min300/$CHANNEL"
FS_OUT="/media/hddshare/general/mae_brain/brain-mae/experiments/$SAMPLE/pretrain0129_hm015_min300/$CHANNEL"
CKPT_FILE="/media/hddshare/general/mae_brain/brain-mae/output_dir/axon_hm/brainmae-vitb-pretrain_32x256_patch16_w_dataset_token_ALL0_instanceMULTI_overlayvol1_rfg4096_Segments_SegNetData0129_2e4_ep400_20260129/checkpoint-399.pth"
MODEL_NAME="axonseg_hm_dense_SegNetData0129_2e4_ep400_20260129"

mkdir -p "$SSD1" "$SSD2" "$FS_OUT"

# 1. Copy stitched TIFFs to SSD1 and convert to raw precomputed on SSD2.
cp -r "$DATASET_ROOT/${CHANNEL}_stitched" "$SSD1/"
precomputed-tif \
    --source "$SSD1/${CHANNEL}_stitched/*.tif*" \
    --dest "$SSD2/raw_precomputed" \
    --format blockfs --n-cores 16 --levels 8 \
    --voxel-size "0.712,0.712,1"

# Keep a filesystem copy before removing the local TIFFs.
cp -r "$SSD2/raw_precomputed" "$FS_OUT/"
find "$FS_OUT/raw_precomputed" -name "precomputed.blockfs" -exec blockfs-rebase {} \;
rm -r "$SSD1/${CHANNEL}_stitched"

# If raw precomputed already exists, replace step 1 above with these commands.
# Edit the source path if it was prepared elsewhere.
# cp -r "$FS_OUT/raw_precomputed" "$SSD2/"
# find "$SSD2/raw_precomputed" -name "precomputed.blockfs" -exec blockfs-rebase {} \;

# 2. Read raw precomputed from SSD2 and write heatmap chunks to SSD1.
# To resume, add --resume_from log_YYYYMMDDHHMM.json to the command below.
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 --nnodes=1 --node_rank=0 \
    -m inference.inference_axonseg_hmonly_whole_brain \
    --schedule_mode dynamic --gpu_memory_fraction 1 \
    --data_path "$SSD2/raw_precomputed" \
    --local_normalize \
    --batch_size 32 --prefetch_workers 2 --io_workers 1 \
    --model_arch mae_vit_base_patch16_1c_32 \
    --checkpoint "$CKPT_FILE" \
    --model "$MODEL_NAME" \
    --input_size 32 256 256 \
    --overlap 4 16 16 \
    --hm_threshold 0.15 \
    --min_intensity 300 \
    --out_dir "$SSD1/prediction_by_25xmodel"

# Save heatmaps, previews, and logs; free SSD2 for the prediction TIFFs.
cp -r "$SSD1/prediction_by_25xmodel" "$FS_OUT/"
rm -r "$SSD2/raw_precomputed"

# 3. Assemble and review the uint16 prediction TIFFs on SSD2.
python -m inference.inference_axonseg_hmonly_whole_brain \
    --mode zstack --zstack_dtype uint16 \
    --heatmap_dir "$SSD1/prediction_by_25xmodel" \
    --out_dir "$SSD2/prediction_by_25xmodel"

python -m inference.inference_axonseg_hmonly_whole_brain \
    --mode zstack-review --zstack_dtype uint16 \
    --heatmap_dir "$SSD1/prediction_by_25xmodel" \
    --out_dir "$SSD2/prediction_by_25xmodel"

# Save prediction TIFFs; free SSD1 for the prediction precomputed volume.
cp -r "$SSD2/prediction_by_25xmodel/." "$FS_OUT/prediction_by_25xmodel/"
rm -r "$SSD1/prediction_by_25xmodel"

# 4. Convert prediction TIFFs on SSD2 to precomputed on SSD1.
precomputed-tif \
    --source "$SSD2/prediction_by_25xmodel/zstack_u16/im_Z_*.tiff" \
    --dest "$SSD1/zstack_u16_pretif" \
    --format blockfs --n-cores 16 --levels 8 \
    --voxel-size "0.712,0.712,1"

# Save and rebase the result, then clear the remaining local intermediates.
cp -r "$SSD1/zstack_u16_pretif" "$FS_OUT/prediction_by_25xmodel/"
find "$FS_OUT/prediction_by_25xmodel/zstack_u16_pretif" -name "precomputed.blockfs" -exec blockfs-rebase {} \;
rm -r "$SSD2/prediction_by_25xmodel" "$SSD1/zstack_u16_pretif"
