#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Reference example: edit the volume, checkpoint, and output paths for your run.
DATA_PATH="${DATA_PATH:-/media/hddshare/general/mae_brain/data/bmae/axon/20240418_11_27_21_Xinyi_Thy1_EGFP_TH_Syto/Ex_488_Em_0_precomputed}"
CHECKPOINT="${CHECKPOINT:-/media/hddshare/general/mae_brain/brain-mae/output_dir/axon_hm/brainmae-vitb-pretrain_32x256_patch16_w_dataset_token_ALL0_instanceMULTI_overlayvol1_rfg4096_Segments_SegNetData0129_2e4_ep400_20260129/checkpoint-399.pth}"
OUT_DIR="${OUT_DIR:-/media/hddshare/general/mae_brain/brain-mae/eval/axonseg_inference/egfp_4x}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" \
    -m inference.inference_axonseg_hmonly_whole_brain \
    --data_path "$DATA_PATH" \
    --model_arch mae_vit_base_patch16_1c_32 \
    --model pretrain_SegNetData0129 \
    --checkpoint "$CHECKPOINT" \
    --input_size 32 256 256 \
    --overlap 4 16 16 \
    --saving_size 512 512 512 \
    --local_normalize \
    --batch_size 1 --prefetch_workers 2 --io_workers 1 \
    --hm_threshold 0.5 \
    --out_dir "$OUT_DIR"
