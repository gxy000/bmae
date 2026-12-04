#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Run one channel at a time in tmux: bash this_script.sh [all|prepare|infer|zstack|precompute]
CHANNEL="Ex_561_Em_561F"
SAMPLE="20260923_16_45_40_xg_08_left_001_Destripe_DONE"
DATASET_ROOT="${DATASET_ROOT:-/media/hddshare/general/Lorenzo/XG/multichannel/$SAMPLE}"
TIFF_SOURCE="${TIFF_SOURCE:-$DATASET_ROOT/${CHANNEL}_stitched}"
RAW_PRECOMPUTED_SOURCE="${RAW_PRECOMPUTED_SOURCE:-$DATASET_ROOT/${CHANNEL}_precomputed}"
SSD1_ROOT="${SSD1_ROOT:-/data}"
SSD2_ROOT="${SSD2_ROOT:-/mnt/ssd4T_202609}"
FS_ROOT="${FS_ROOT:-/media/hddshare/general/mae_brain/brain-mae/experiments}"
RUN_NAME="${RUN_NAME:-pretrain0129_hm015_min300}"
FS_RUN="$FS_ROOT/$SAMPLE/$RUN_NAME/$CHANNEL"
CHECKPOINT="${CHECKPOINT:-/media/hddshare/general/mae_brain/brain-mae/output_dir/axon_hm/brainmae-vitb-pretrain_32x256_patch16_w_dataset_token_ALL0_instanceMULTI_overlayvol1_rfg4096_Segments_SegNetData0129_2e4_ep400_20260129/checkpoint-399.pth}"
VOXEL_SIZE="${VOXEL_SIZE:-0.712,0.712,1}"
MODULE="inference.inference_axonseg_hmonly_whole_brain"
STAGE="${1:-all}"
case "$STAGE" in all|prepare|infer|zstack|precompute) ;; *) echo "Use all, prepare, infer, zstack, or precompute" >&2; exit 2 ;; esac

# SSD1 and SSD2 must be distinct existing filesystems. Never clear other experiments.
[[ -d "$SSD1_ROOT" && -d "$SSD2_ROOT" ]] || { echo "Mount both SSDs first." >&2; exit 1; }
[[ "$(stat -c %d "$SSD1_ROOT")" != "$(stat -c %d "$SSD2_ROOT")" ]] || { echo "Choose two different SSD filesystems." >&2; exit 1; }
if [[ "$STAGE" == all || "$STAGE" == infer ]]; then
    [[ -f "$CHECKPOINT" ]] || { echo "Set CHECKPOINT to an existing model file: $CHECKPOINT" >&2; exit 1; }
fi
WORK1="$SSD1_ROOT/mae_brain/experiments/$SAMPLE/$RUN_NAME/$CHANNEL"
WORK2="$SSD2_ROOT/mae_brain/experiments/$SAMPLE/$RUN_NAME/$CHANNEL"
LOCAL_TIFFS="$WORK1/raw_tiffs"
LOCAL_RAW="$WORK2/raw_precomputed"
LOCAL_CHUNKS="$WORK1/prediction_by_25xmodel"
LOCAL_ZSTACK="$WORK2/prediction_by_25xmodel/zstack_u16"
LOCAL_PRED_PRETIF="$WORK1/zstack_u16_pretif"
FS_RAW="$FS_RUN/raw_precomputed"
FS_PRED="$FS_RUN/prediction_by_25xmodel"
mkdir -p "$WORK1" "$WORK2" "$FS_RUN"
exec 9>"$SSD1_ROOT/mae_brain/experiments/.neuriteseg_two_ssd.lock"
flock -n 9 || { echo "Another channel is using this SSD pair; run channels sequentially." >&2; exit 1; }
df -h "$SSD1_ROOT" "$SSD2_ROOT"

# Copy, then check for missing/different-size files before any local cleanup.
archive() {
    local pending
    mkdir -p "$2"
    rsync -rtL --partial --no-whole-file --info=progress2 -- "$1/" "$2/"
    pending="$(rsync -rln --size-only --out-format='%n' -- "$1/" "$2/")"
    [[ -z "$pending" ]] || { printf 'Archive verification failed:\n%s\n' "$pending" >&2; return 1; }
}
rebase() {
    (
        cd "$1"
        rm -f .rebase_failed
        # find itself can succeed when an -exec command fails; retain that failure.
        find . -name "precomputed.blockfs" \( -exec blockfs-rebase {} \; -o -exec touch .rebase_failed \; \)
        [[ ! -e .rebase_failed ]] || { echo "BlockFS rebase failed in $1" >&2; exit 1; }
    )
}
remove_local() {
    case "$1" in
        "$LOCAL_TIFFS"|"$LOCAL_RAW"|"$LOCAL_CHUNKS"|"$LOCAL_ZSTACK"|"$LOCAL_PRED_PRETIF") rm -rf -- "$1" ;;
        *) echo "Refusing to delete outside this channel's intermediate folders: $1" >&2; exit 1 ;;
    esac
}

# 1. Raw TIFFs on SSD1 -> raw precomputed on SSD2 -> persistent filesystem copy.
# Reuse an existing filesystem precomputed dataset when available.
if [[ "$STAGE" == all || "$STAGE" == prepare ]]; then
    if [[ ! -f "$FS_RUN/.raw_ready" ]]; then
        if [[ -f "$RAW_PRECOMPUTED_SOURCE/info" ]]; then
            printf '%s\n' "$RAW_PRECOMPUTED_SOURCE" > "$FS_RUN/raw_source.txt"
        else
            mkdir -p "$LOCAL_TIFFS" "$LOCAL_RAW"
            rsync -rtL --partial --no-whole-file --info=progress2 -- "$TIFF_SOURCE/" "$LOCAL_TIFFS/"
            precomputed-tif --source "$LOCAL_TIFFS/*.tif*" --dest "$LOCAL_RAW" \
                --format blockfs --n-cores "${N_CORES:-16}" --levels 8 --voxel-size "$VOXEL_SIZE"
            archive "$LOCAL_RAW" "$FS_RAW"
            rebase "$FS_RAW"
            printf '%s\n' "$FS_RAW" > "$FS_RUN/raw_source.txt"
        fi
        touch "$FS_RUN/.raw_ready"
    fi
    remove_local "$LOCAL_TIFFS"
fi

# 2. Raw precomputed on SSD2 -> heatmap chunks on SSD1 -> filesystem archive.
if [[ "$STAGE" == all || "$STAGE" == infer ]]; then
    [[ -f "$FS_RUN/.raw_ready" ]] || { echo "Run the prepare stage first." >&2; exit 1; }
    if [[ ! -f "$FS_RUN/.infer_done" ]]; then
        RAW_SOURCE="$(cat "$FS_RUN/raw_source.txt")"
        mkdir -p "$LOCAL_RAW" "$LOCAL_CHUNKS"
        rsync -rtL --partial --no-whole-file --info=progress2 -- "$RAW_SOURCE/" "$LOCAL_RAW/"
        rebase "$LOCAL_RAW"
        # Keep unfinished rank logs so interrupted inference can resume on these same GPUs.
        if [[ ! -f "$LOCAL_CHUNKS/.inference_finished" ]]; then
            latest=""
            for log in "$LOCAL_CHUNKS"/log_*.json; do
                [[ -f "$log" && "$log" != *.rank*.json ]] || continue
                if [[ -z "$latest" || "$log" -nt "$latest" ]]; then latest="$log"; fi
            done
            resume_args=()
            [[ -z "$latest" ]] || resume_args=(--resume_from "$latest")
            launcher=(python -m "$MODULE")
            if (( ${NPROC_PER_NODE:-2} > 1 )); then
                launcher=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" -m "$MODULE")
            fi
            CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" "${launcher[@]}" \
                --schedule_mode dynamic --gpu_memory_fraction 1 \
                --data_path "$LOCAL_RAW" --local_normalize \
                --batch_size "${BATCH_SIZE:-32}" --prefetch_workers 2 --io_workers 1 \
                --model_arch mae_vit_base_patch16_1c_32 --checkpoint "$CHECKPOINT" \
                --model axonseg_hm_dense_SegNetData0129_2e4_ep400_20260129 \
                --input_size 32 256 256 --overlap 4 16 16 --saving_size 512 512 512 \
                --hm_threshold 0.15 --min_intensity 300 \
                "${resume_args[@]}" --out_dir "$LOCAL_CHUNKS"
            touch "$LOCAL_CHUNKS/.inference_finished"
        fi
        archive "$LOCAL_CHUNKS" "$FS_PRED"
        touch "$FS_RUN/.infer_done"
    fi
    # Raw data is recoverable from raw_source.txt; free SSD2 for the z-stack.
    remove_local "$LOCAL_RAW"
fi

# 3. Heatmap chunks on SSD1 -> uint16 TIFF slices on SSD2 -> filesystem archive.
if [[ "$STAGE" == all || "$STAGE" == zstack ]]; then
    [[ -f "$FS_RUN/.infer_done" ]] || { echo "Run the infer stage first." >&2; exit 1; }
    # Also finish cleanup if the previous process stopped just after archival.
    remove_local "$LOCAL_RAW"
    if [[ ! -f "$FS_RUN/.zstack_done" ]]; then
        mkdir -p "$LOCAL_CHUNKS" "$LOCAL_ZSTACK"
        rsync -rtL --partial --no-whole-file --info=progress2 \
            --exclude='/zstack_u16/' --exclude='/zstack_u16_pretif/' -- "$FS_PRED/" "$LOCAL_CHUNKS/"
        python -m "$MODULE" --mode zstack --zstack_dtype uint16 \
            --heatmap_dir "$LOCAL_CHUNKS" --out_dir "$WORK2/prediction_by_25xmodel"
        python -m "$MODULE" --mode zstack-review --zstack_dtype uint16 \
            --heatmap_dir "$LOCAL_CHUNKS" --out_dir "$WORK2/prediction_by_25xmodel"
        archive "$LOCAL_ZSTACK" "$FS_PRED/zstack_u16"
        touch "$FS_RUN/.zstack_done"
    fi
    # Heatmaps, MIPs, and logs were archived by infer; free SSD1 for prediction precompute.
    remove_local "$LOCAL_CHUNKS"
fi

# 4. Prediction TIFF slices on SSD2 -> prediction precomputed on SSD1 -> filesystem archive.
if [[ "$STAGE" == all || "$STAGE" == precompute ]]; then
    [[ -f "$FS_RUN/.zstack_done" ]] || { echo "Run the zstack stage first." >&2; exit 1; }
    remove_local "$LOCAL_RAW"
    remove_local "$LOCAL_CHUNKS"
    if [[ ! -f "$FS_RUN/.precompute_done" ]]; then
        mkdir -p "$LOCAL_ZSTACK" "$LOCAL_PRED_PRETIF"
        rsync -rtL --partial --no-whole-file --info=progress2 -- "$FS_PRED/zstack_u16/" "$LOCAL_ZSTACK/"
        precomputed-tif --source "$LOCAL_ZSTACK/im_Z_*.tiff" --dest "$LOCAL_PRED_PRETIF" \
            --format blockfs --n-cores "${N_CORES:-16}" --levels 8 --voxel-size "$VOXEL_SIZE"
        archive "$LOCAL_PRED_PRETIF" "$FS_PRED/zstack_u16_pretif"
        rebase "$FS_PRED/zstack_u16_pretif"
        touch "$FS_RUN/.precompute_done"
    fi
    remove_local "$LOCAL_ZSTACK"
    remove_local "$LOCAL_PRED_PRETIF"
fi

echo "Finished $CHANNEL stage=$STAGE. Persistent data and results: $FS_RUN"
