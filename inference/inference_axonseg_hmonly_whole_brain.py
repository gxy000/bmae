"""Whole-brain neurite heatmap inference recovered from the original repository.

Run as: python -m inference.inference_axonseg_hmonly_whole_brain --help
The historical hmonly filename refers to exported heatmaps. The supported model
is models_mae_axon_hm_multidata, shared with neurite training and evaluation.
"""

import argparse
import json
import os
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tqdm import tqdm

from util.bmae_utils import pretif_open
from util.transforms import normalize_by_percentile
import models_mae_axon_hm_multidata as models_mae_axon_hm


def get_args_parser():
    parser = argparse.ArgumentParser("Whole-brain neurite heatmap inference")

    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="path to pretif folder or tif/tiff volume (required for infer mode)",
    )
    parser.add_argument(
        "--local_normalize",
        action="store_true",
        help="normalize each model input patch by local percentiles",
    )

    parser.add_argument(
        "--model_arch",
        "--model_archs",
        dest="model_arch",
        type=str,
        default=None,
        help="model architecture name (required for infer mode)",
    )
    parser.add_argument(
        "--model",
        "--models",
        dest="model",
        type=str,
        default=None,
        help="model label recorded in output logs (required for infer mode)",
    )
    parser.add_argument(
        "--checkpoint",
        "--checkpoints",
        dest="checkpoint",
        type=str,
        default="checkpoint-399.pth",
        help="checkpoint file name or absolute path",
    )
    parser.add_argument("--device", type=str, default="cuda", help="device to run inference on")

    parser.add_argument(
        "--input_size", nargs="+", type=int, default=[32, 256, 256], help="model input size in zyx"
    )
    parser.add_argument(
        "--overlap",
        nargs="+",
        type=int,
        default=[4, 16, 16],
        help="double-sided context overlap in zyx",
    )
    parser.add_argument(
        "--saving_size",
        nargs="+",
        type=int,
        default=[512, 512, 512],
        help="saved heatmap chunk size in zyx",
    )

    parser.add_argument(
        "--hm_threshold", type=float, default=0.1, help="heatmap threshold for stats and mip mask"
    )
    parser.add_argument(
        "--heatmap_tile_size",
        nargs=3,
        type=int,
        default=None,
        help="Tile size in z y x for counting positives from saved heatmap chunks",
    )
    parser.add_argument(
        "--heatmap",
        action="store_true",
        help="In heatmap_counts mode, also write blockwise uint16 density TIFF volume and z-stack outputs. "
        "In heatmap_density mode, also write a single uint16 BigTIFF in addition to the z-stack.",
    )
    parser.add_argument(
        "--min_intensity",
        type=float,
        default=0.0,
        help="skip chunk when raw max intensity <= this value",
    )

    parser.add_argument(
        "--out_dir",
        type=str,
        default="/media/hddshare/general/mae_brain/brain-mae/eval/axonseg_inference/whole_brain",
        help="output directory for heatmap chunks, mips, and resume json",
    )
    parser.add_argument(
        "--heatmap_dir",
        type=str,
        default=None,
        help="Input directory for saved heatmap chunks in zstack/ims/heatmap_counts/heatmap_density modes. "
        "Defaults to --out_dir. May point to a run directory containing heatmap/ or directly to the heatmap chunk directory.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="resume JSON path, absolute or relative to out_dir; new runs write log_<timestamp>.json",
    )

    # mode selection
    parser.add_argument(
        "--mode",
        type=str,
        default="infer",
        choices=[
            "infer",
            "zstack",
            "zstack-review",
            "ims",
            "pretif2zstack",
            "heatmap_counts",
            "heatmap_density",
            "merge_channels",
        ],
        help='Operation mode: "infer" runs inference, "zstack" assembles z-slices from chunk files, '
        '"zstack-review" scans z-stack slices and regenerates missing/zero/invalid slices, '
        '"ims" exports chunks to Imaris .ims file (uint16 0-100), '
        '"pretif2zstack" converts the raw input volume to per-z TIFF slices, '
        '"heatmap_counts" counts positive voxels per tile from saved heatmap chunks and '
        "stores positive density scaled to uint16 range per tile, "
        '"heatmap_density" writes per-pixel positive density from a centered sliding heatmap tile, '
        '"merge_channels" copies sorted per-z TIFFs from --indirs into {out_dir}/{out_folder} '
        "as dense im_C{channel}_Z_{z:05d}.tiff slices",
    )
    parser.add_argument(
        "--indirs",
        nargs="+",
        type=str,
        default=None,
        help="Input TIFF directories for merge_channels mode. Directory order defines channel 0, 1, ...",
    )
    parser.add_argument(
        "--out_folder",
        type=str,
        default=None,
        help="Folder name under out_dir for merge_channels output (default: multi_channel)",
    )
    parser.add_argument(
        "--zstack_out_dir",
        type=str,
        default=None,
        help="Output directory for z-stack TIFF slices (default: {out_dir}/zstack)",
    )
    parser.add_argument(
        "--zstack_resume_json",
        type=str,
        default=None,
        help="Path to resume JSON for z-stack assembly (auto-detected if not provided)",
    )
    parser.add_argument(
        "--zstack_dtype",
        type=str,
        default="float32",
        choices=["float32", "uint16"],
        help='Data type for z-stack output. For "zstack": float32 stores [0,1] values and '
        'uint16 scales to 0-100. For "pretif2zstack": float32 preserves raw values and '
        "uint16 writes uint16 TIFF slices (scaling [0,1] floats to 0-65535).",
    )

    # ims export options
    parser.add_argument(
        "--ims_output",
        type=str,
        default=None,
        help="Output .ims file path (default: {out_dir}/prediction.ims)",
    )
    parser.add_argument(
        "--voxel_size",
        nargs=3,
        type=float,
        default=[0.3, 0.3, 1.0],
        help="Voxel size in microns as X Y Z (default: 0.3 0.3 1.0)",
    )

    # performance tuning
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Requested number of patches to batch for GPU inference. If --gpu_memory_fraction is "
        "set below 1, the effective batch size is scaled by that fraction.",
    )
    parser.add_argument(
        "--prefetch_workers",
        type=int,
        default=2,
        help="Number of threads for prefetching patches from volume",
    )
    parser.add_argument(
        "--io_workers", type=int, default=1, help="Number of threads for async chunk/MIP writing"
    )
    parser.add_argument(
        "--gpu_memory_fraction",
        type=float,
        default=None,
        help="Optional per-process PyTorch CUDA memory cap as a fraction of total GPU memory, "
        "e.g. 0.8 for 80%%. Applies to each torchrun worker independently.",
    )
    parser.add_argument(
        "--schedule_mode",
        type=str,
        default="static",
        choices=["static", "dynamic"],
        help="Distributed chunk scheduling mode. static shards chunks by rank. dynamic lets ranks "
        "atomically claim the next unfinished chunk, which is useful when multiple workers "
        "share GPUs or chunk runtimes are uneven.",
    )
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        dest="local_rank",
        type=int,
        default=-1,
        help="Torchrun local rank for sharded multi-GPU inference",
    )
    parser.add_argument(
        "--rank", type=int, default=-1, help="Global rank for sharded multi-GPU inference"
    )
    parser.add_argument(
        "--world_size", type=int, default=1, help="World size for sharded multi-GPU inference"
    )
    return parser


def _as_zyx_tuple(values, name):
    if isinstance(values, int):
        v = int(values)
        return (v, v, v)
    if values is None:
        raise ValueError(f"{name} must be provided.")
    if len(values) == 1:
        v = int(values[0])
        return (v, v, v)
    if len(values) != 3:
        raise ValueError(f"{name} must have 1 or 3 values, got {values}.")
    return tuple(int(v) for v in values)


def _to_3d_numpy(arr, dtype=np.float32):
    out = np.asarray(arr, dtype=dtype)
    while out.ndim > 3:
        if out.shape[0] != 1:
            break
        out = out[0]
    if out.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {out.shape}.")
    return out


def _open_volume_reader(data_path):
    if data_path is None:
        raise ValueError("`--data_path` is required for unlabeled whole-brain inference.")
    p = Path(data_path)
    if p.is_dir():
        return pretif_open(p)
    suffix = p.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        try:
            return tifffile.memmap(str(p))
        except Exception:
            return tifffile.imread(str(p))
    return pretif_open(p)


def _get_volume_shape_zyx(volume):
    if not hasattr(volume, "shape"):
        raise ValueError("Volume reader must expose `.shape`.")
    shape = tuple(int(v) for v in volume.shape)
    if len(shape) < 3:
        raise ValueError(f"Volume shape is invalid: {shape}")
    return tuple(shape[-3:])


def _read_z_slice(volume, z_index, volume_shape):
    z_index = int(z_index)
    if z_index < 0 or z_index >= int(volume_shape[0]):
        raise IndexError(f"z index {z_index} is out of bounds for volume shape {volume_shape}.")

    arr = np.asarray(volume[z_index : z_index + 1, 0 : volume_shape[1], 0 : volume_shape[2]])
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D z slice, got shape {arr.shape}.")
    return arr


def _build_chunk_positions(volume_shape, saving_size):
    z_size, y_size, x_size = volume_shape
    sz, sy, sx = saving_size
    positions = []
    for z0 in range(0, z_size, sz):
        for y0 in range(0, y_size, sy):
            for x0 in range(0, x_size, sx):
                positions.append((z0, y0, x0))
    return positions


def _global_write_starts_for_chunk(chunk_start, chunk_end, volume_size, inner_stride):
    starts = []
    for start in range(0, volume_size, inner_stride):
        write_end = min(start + inner_stride, volume_size)
        if start < chunk_end and write_end > chunk_start:
            starts.append(start)
    return starts


def _axis_indices_with_tail_pad(origin, length, volume_size):
    raw = origin + np.arange(length, dtype=np.int64)
    idx = raw.copy()
    valid = (raw >= 0) & (raw < volume_size)

    tail_pos = np.where(raw >= volume_size)[0]
    pad_len = int(tail_pos.size)
    if pad_len > 0 and origin > 0:
        src = np.arange(origin - pad_len, origin, dtype=np.int64)
        src_valid = (src >= 0) & (src < volume_size)
        idx[tail_pos[src_valid]] = src[src_valid]
        valid[tail_pos[src_valid]] = True

    if volume_size > 0:
        safe_idx = np.clip(idx, 0, volume_size - 1)
    else:
        safe_idx = np.zeros_like(idx)
        valid[:] = False
    return safe_idx, valid


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an int, got {value!r}.") from exc


def _configure_cuda_memory_fraction(args, device, prefix=""):
    fraction = getattr(args, "gpu_memory_fraction", None)
    if fraction is None:
        return

    if device.type != "cuda":
        raise ValueError("--gpu_memory_fraction can only be used with a CUDA device.")

    fraction = float(fraction)
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"--gpu_memory_fraction must be in (0, 1], got {fraction}.")

    torch.cuda.set_per_process_memory_fraction(fraction, device)
    total_gib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    print(
        f"{prefix}PyTorch CUDA memory cap set to {fraction:.3f} of {device} "
        f"({total_gib * fraction:.2f} GiB of {total_gib:.2f} GiB total)."
    )


def _effective_batch_size(args, prefix=""):
    requested_batch_size = max(1, int(args.batch_size))
    fraction = getattr(args, "gpu_memory_fraction", None)
    if fraction is None:
        return requested_batch_size

    fraction = float(fraction)
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"--gpu_memory_fraction must be in (0, 1], got {fraction}.")

    scaled_batch_size = max(1, int(np.floor(requested_batch_size * fraction)))
    if scaled_batch_size != requested_batch_size:
        print(
            f"{prefix}Using effective batch_size={scaled_batch_size} "
            f"from requested batch_size={requested_batch_size} and gpu_memory_fraction={fraction:.3f}."
        )
    return scaled_batch_size


def _get_dist_context(args):
    local_rank = int(getattr(args, "local_rank", -1))
    rank = int(getattr(args, "rank", -1))
    world_size = int(getattr(args, "world_size", 1))

    env_local_rank = _env_int("LOCAL_RANK", -1)
    env_rank = _env_int("RANK", -1)
    env_world_size = _env_int("WORLD_SIZE", 1)

    if local_rank < 0 and env_local_rank >= 0:
        local_rank = env_local_rank
    if rank < 0 and env_rank >= 0:
        rank = env_rank
    if world_size <= 1 and env_world_size > 1:
        world_size = env_world_size

    distributed = world_size > 1 or rank >= 0 or local_rank >= 0
    if not distributed:
        device_arg = str(args.device)
        if device_arg == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda:0")
        else:
            device = torch.device(device_arg)
        return {
            "distributed": False,
            "rank": 0,
            "local_rank": 0,
            "world_size": 1,
            "device": device,
        }

    if world_size <= 1 or rank < 0 or local_rank < 0:
        raise ValueError(
            "Distributed inference requires valid rank/local_rank/world_size. "
            "Launch with torchrun or pass --rank/--local_rank/--world_size explicitly."
        )

    device_arg = str(args.device)
    if device_arg == "cuda":
        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if cuda_count <= 0:
            device = torch.device("cuda")
        else:
            device = torch.device(f"cuda:{local_rank % cuda_count}")
    elif device_arg.startswith("cuda:"):
        requested_idx = int(device_arg.split(":", 1)[1])
        if requested_idx != local_rank:
            raise ValueError(
                f"In distributed mode, --device {device_arg} conflicts with local_rank={local_rank}. "
                "Use --device cuda so each torchrun worker selects its own GPU. "
                "When nproc_per_node exceeds visible GPU count, --device cuda maps ranks modulo GPU count."
            )
        device = torch.device(device_arg)
    else:
        device = torch.device(device_arg)

    return {
        "distributed": True,
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device,
    }


def _init_dist_context(args):
    ctx = _get_dist_context(args)
    if ctx["device"].type == "cuda":
        torch.cuda.set_device(ctx["device"])
        if (
            ctx["distributed"]
            and ctx["device"].index is not None
            and ctx["local_rank"] != ctx["device"].index
        ):
            print(
                f"{_rank_prefix(ctx)}Using {ctx['device']} for local_rank={ctx['local_rank']} "
                "because local ranks are mapped modulo visible GPU count."
            )
        _configure_cuda_memory_fraction(args, ctx["device"], _rank_prefix(ctx))
        backend = "nccl"
    else:
        _configure_cuda_memory_fraction(args, ctx["device"], _rank_prefix(ctx))
        backend = "gloo"

    if not ctx["distributed"]:
        return ctx

    if not dist.is_available():
        raise RuntimeError("torch.distributed is not available in this environment.")
    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend, init_method="env://", rank=ctx["rank"], world_size=ctx["world_size"],
        )
    return ctx


def _destroy_dist_context(ctx):
    if ctx.get("distributed") and dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _rank_prefix(ctx):
    if not ctx.get("distributed"):
        return ""
    return f"[rank {ctx['rank']}/{ctx['world_size']} local {ctx['local_rank']}] "


def _rank_resume_path(resume_path, rank):
    path = Path(resume_path)
    stem = re.sub(r"\.rank\d+$", "", path.stem)
    return path.with_name(f"{stem}.rank{int(rank):03d}{path.suffix}")


def _canonical_resume_path(resume_path):
    path = Path(resume_path)
    stem = re.sub(r"\.rank\d+$", "", path.stem)
    return path.with_name(f"{stem}{path.suffix}")


def _build_dist_metadata(ctx, **extra):
    metadata = {
        "world_size": int(ctx["world_size"]),
        "rank": int(ctx["rank"]),
        "local_rank": int(ctx["local_rank"]),
    }
    metadata.update(extra)
    return metadata


def _read_patch_with_padding(volume, volume_shape, start_zyx, size_zyx):
    oz, oy, ox = (int(v) for v in start_zyx)
    sz, sy, sx = (int(v) for v in size_zyx)
    z_size, y_size, x_size = (int(v) for v in volume_shape)

    z_idx, z_valid = _axis_indices_with_tail_pad(oz, sz, z_size)
    y_idx, y_valid = _axis_indices_with_tail_pad(oy, sy, y_size)
    x_idx, x_valid = _axis_indices_with_tail_pad(ox, sx, x_size)

    if z_size <= 0 or y_size <= 0 or x_size <= 0:
        return np.zeros((sz, sy, sx), dtype=np.float32)

    z0, z1 = int(z_idx.min()), int(z_idx.max()) + 1
    y0, y1 = int(y_idx.min()), int(y_idx.max()) + 1
    x0, x1 = int(x_idx.min()), int(x_idx.max()) + 1
    src = _to_3d_numpy(volume[z0:z1, y0:y1, x0:x1], dtype=np.float32)
    patch = src[np.ix_(z_idx - z0, y_idx - y0, x_idx - x0)].astype(np.float32, copy=False)

    # Negative starts still stay zero; only tail overflow is filled from immediately
    # before the current origin, matching the test helper.
    valid_mask = z_valid[:, None, None] & y_valid[None, :, None] & x_valid[None, None, :]
    if not np.all(valid_mask):
        patch = patch.copy()
        patch *= valid_mask.astype(patch.dtype)
    return patch


def _extract_pred_hm_np(outputs):
    if "pred_hm" not in outputs:
        raise KeyError("Model output does not contain `pred_hm`.")
    hm = outputs["pred_hm"]
    if torch.is_tensor(hm):
        hm = hm.detach().cpu().numpy()
    hm = np.asarray(hm)
    if hm.ndim == 5:
        if hm.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, got pred_hm shape {hm.shape}.")
        hm = hm[0]
        if hm.ndim == 4 and hm.shape[0] == 1:
            hm = hm[0]
    elif hm.ndim == 4:
        if hm.shape[0] == 1:
            hm = hm[0]
    if hm.ndim != 3:
        raise ValueError(f"Expected 3D pred_hm, got shape {hm.shape}.")
    return hm.astype(np.float32, copy=False)


def _resize_hm_patch_to_input(hm_patch, input_size_zyx):
    hm_patch = np.asarray(hm_patch, dtype=np.float32)
    target = tuple(int(v) for v in input_size_zyx)
    if hm_patch.shape == target:
        return hm_patch

    if all(hm_patch.shape[i] > 0 and target[i] % hm_patch.shape[i] == 0 for i in range(3)):
        rz, ry, rx = (target[i] // hm_patch.shape[i] for i in range(3))
        up = hm_patch
        if rz > 1:
            up = np.repeat(up, rz, axis=0)
        if ry > 1:
            up = np.repeat(up, ry, axis=1)
        if rx > 1:
            up = np.repeat(up, rx, axis=2)
        if up.shape == target:
            return up

    hm_t = torch.from_numpy(hm_patch[None, None])
    hm_up = F.interpolate(hm_t, size=target, mode="trilinear", align_corners=False)
    return hm_up[0, 0].numpy()


def _save_resume_state(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_path, path)


def _load_resume_state(path):
    with open(path, "r") as f:
        state = json.load(f)
    if not isinstance(state, dict):
        raise ValueError(f"Invalid resume json: expected dict, got {type(state)}")
    return state


def _volume_end_from_state(volume_shape_value):
    if (
        isinstance(volume_shape_value, list)
        and len(volume_shape_value) == 2
        and all(isinstance(v, list) and len(v) == 3 for v in volume_shape_value)
    ):
        return tuple(int(v) for v in volume_shape_value[1])
    if isinstance(volume_shape_value, list) and len(volume_shape_value) == 3:
        return tuple(int(v) for v in volume_shape_value)
    raise ValueError("Resume json `volume_shape` must be [[z0,y0,x0],[z1,y1,x1]] or [z,y,x].")


def _record_chunk_stats(stats, start_zyx, num_pos):
    z0, y0, x0 = (int(v) for v in start_zyx)
    z_key = f"z_{z0}"
    y_key = f"y_{y0}"
    x_key = f"x_{x0}"
    if z_key not in stats:
        stats[z_key] = {}
    if y_key not in stats[z_key]:
        stats[z_key][y_key] = {}
    stats[z_key][y_key][x_key] = int(num_pos)


def _make_chunk_record(
    start_zyx,
    end_zyx,
    *,
    num_pos=0,
    skipped=False,
    heatmap_path=None,
    mip_head_path=None,
    mip_tail_path=None,
    processing_time_seconds=None,
    compute_time_seconds=None,
    write_time_seconds=None,
    rank=None,
    device=None,
):
    record = {
        "range": [[int(v) for v in start_zyx], [int(v) for v in end_zyx],],
        "num_pos": int(num_pos),
        "skipped": bool(skipped),
    }
    if heatmap_path is not None:
        record["heatmap_tif"] = str(heatmap_path)
    if mip_head_path is not None:
        record["mip_head_png"] = str(mip_head_path)
    if mip_tail_path is not None:
        record["mip_tail_png"] = str(mip_tail_path)
    if processing_time_seconds is not None:
        record["processing_time_seconds"] = float(processing_time_seconds)
    if compute_time_seconds is not None:
        record["compute_time_seconds"] = float(compute_time_seconds)
    if write_time_seconds is not None:
        record["write_time_seconds"] = float(write_time_seconds)
    if rank is not None:
        record["rank"] = int(rank)
    if device is not None:
        record["device"] = str(device)
    return record


def _record_chunk_record(chunks, start_zyx, record):
    chunks[_chunk_key_from_position(start_zyx)] = record


def _merge_chunk_stats(dst_stats, src_stats):
    for z_key, y_map in src_stats.items():
        if z_key not in dst_stats:
            dst_stats[z_key] = {}
        for y_key, x_map in y_map.items():
            if y_key not in dst_stats[z_key]:
                dst_stats[z_key][y_key] = {}
            for x_key, value in x_map.items():
                dst_stats[z_key][y_key][x_key] = int(value)


def _merge_chunk_records(dst_chunks, src_chunks):
    for chunk_key, record in src_chunks.items():
        dst_chunks[chunk_key] = record


def _summarize_chunk_timing(chunks):
    processed_chunk_count = len(chunks)
    timed_values = []
    for record in chunks.values():
        if not isinstance(record, dict):
            continue
        value = record.get("processing_time_seconds")
        if value is not None:
            timed_values.append(float(value))
    total = float(sum(timed_values))
    count = len(timed_values)
    average = total / count if count else 0.0
    return {
        "processed_chunk_count": int(processed_chunk_count),
        "timed_chunk_count": int(count),
        "total_chunk_processing_seconds": total,
        "average_chunk_processing_seconds": float(average),
    }


def _refresh_resume_time_stats(state):
    chunks = state.get("chunks", {})
    if chunks is None:
        chunks = {}
    if not isinstance(chunks, dict):
        raise ValueError(f"Invalid `chunks` entry in resume json: {type(chunks)}")
    state["chunks"] = chunks
    state["time_stats"] = _summarize_chunk_timing(chunks)
    return state


def _chunk_key_from_position(position):
    z0, y0, x0 = (int(v) for v in position)
    return f"z{z0}_y{y0}_x{x0}"


def _dynamic_work_dir(canonical_resume_path):
    path = Path(canonical_resume_path)
    return path.with_name(f"{path.stem}.dynamic_work")


def _dynamic_claim_path(work_dir, position):
    return Path(work_dir) / f"{_chunk_key_from_position(position)}.claim.json"


def _dynamic_done_path(work_dir, position):
    return Path(work_dir) / f"{_chunk_key_from_position(position)}.done.json"


def _prepare_dynamic_work_dir(work_dir, positions, prefix=""):
    """Create the work directory and clear stale claims from previous interrupted runs."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    valid_keys = {_chunk_key_from_position(position) for position in positions}
    removed = 0
    for claim_path in work_dir.glob("*.claim.json"):
        key = claim_path.name[: -len(".claim.json")]
        done_path = work_dir / f"{key}.done.json"
        if key not in valid_keys or not done_path.exists():
            try:
                claim_path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
    if removed:
        print(f"{prefix}Cleared {removed} stale dynamic scheduler claim file(s) in {work_dir}.")


def _claim_dynamic_position(work_dir, position, ctx):
    done_path = _dynamic_done_path(work_dir, position)
    if done_path.exists():
        return False

    claim_path = _dynamic_claim_path(work_dir, position)
    payload = {
        "position": [int(v) for v in position],
        "rank": int(ctx["rank"]),
        "local_rank": int(ctx["local_rank"]),
        "device": str(ctx["device"]),
        "pid": int(os.getpid()),
        "claimed_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }
    try:
        fd = os.open(str(claim_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        return False

    with os.fdopen(fd, "w") as f:
        json.dump(payload, f, indent=2)
    return True


def _claim_next_dynamic_position(work_dir, positions, ctx):
    for position in positions:
        if _claim_dynamic_position(work_dir, position, ctx):
            return tuple(int(v) for v in position)
    return None


def _mark_dynamic_position_done(work_dir, position, ctx, *, skipped, num_pos=None, record=None):
    payload = {
        "position": [int(v) for v in position],
        "rank": int(ctx["rank"]),
        "local_rank": int(ctx["local_rank"]),
        "device": str(ctx["device"]),
        "pid": int(os.getpid()),
        "skipped": bool(skipped),
        "num_pos": None if num_pos is None else int(num_pos),
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }
    if record is not None:
        payload["record"] = record
    done_path = _dynamic_done_path(work_dir, position)
    _save_resume_state(done_path, payload)
    try:
        _dynamic_claim_path(work_dir, position).unlink()
    except FileNotFoundError:
        pass


def _count_dynamic_done(work_dir):
    return sum(1 for _ in Path(work_dir).glob("*.done.json"))


def _load_dynamic_done_marker(work_dir, position):
    done_path = _dynamic_done_path(work_dir, position)
    if not done_path.exists():
        return None
    return _load_resume_state(done_path)


def _iter_resume_json_states(out_dir, *, include_rank_shards=False):
    for json_path in sorted(
        Path(out_dir).glob("log_*.json"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        try:
            state = _load_resume_state(json_path)
        except Exception:
            continue
        if not include_rank_shards and state.get("resume_kind") == "rank_shard":
            continue
        yield json_path, state


def _find_latest_auto_resume_json(out_dir):
    for json_path, state in _iter_resume_json_states(out_dir):
        return json_path, state
    return None, None


_CHUNK_RE = re.compile(r"z(\d+)_y(\d+)_x(\d+)\.tif$")


def _parse_chunk_filename(filename):
    m = _CHUNK_RE.search(filename)
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _discover_chunks(heatmap_dir):
    chunks = {}
    for f in Path(heatmap_dir).glob("z*_y*_x*.tif"):
        coords = _parse_chunk_filename(f.name)
        if coords is not None:
            chunks[coords] = f
    return chunks


def _resolve_heatmap_input_dirs(args):
    """Return (resume_dir, chunk_dir) for saved heatmap input."""
    base_dir = Path(args.heatmap_dir) if getattr(args, "heatmap_dir", None) else Path(args.out_dir)
    nested_chunk_dir = base_dir / "heatmap"

    if nested_chunk_dir.is_dir():
        return base_dir, nested_chunk_dir

    if base_dir.is_dir() and (base_dir.name == "heatmap" or any(base_dir.glob("z*_y*_x*.tif"))):
        resume_dir = base_dir.parent if base_dir.name == "heatmap" else base_dir
        return resume_dir, base_dir

    if base_dir.name == "heatmap":
        return base_dir.parent, base_dir
    return base_dir, nested_chunk_dir


def _infer_volume_shape_from_chunks(chunks, saving_size):
    if not chunks:
        raise FileNotFoundError("No chunk files found; cannot infer volume shape.")
    z_max = max(z0 for (z0, _, _) in chunks) + saving_size[0]
    y_max = max(y0 for (_, y0, _) in chunks) + saving_size[1]
    x_max = max(x0 for (_, _, x0) in chunks) + saving_size[2]
    return (z_max, y_max, x_max)


def _resolve_zstack_output_dir(args, use_uint16=None):
    if use_uint16 is None:
        use_uint16 = getattr(args, "zstack_dtype", "float32") == "uint16"
    if args.zstack_out_dir:
        return Path(args.zstack_out_dir)
    return Path(args.out_dir) / ("zstack_u16" if use_uint16 else "zstack")


def _zstack_slice_path(zstack_dir, z):
    return Path(zstack_dir) / f"im_Z_{int(z):05d}.tiff"


def _zstack_slice_has_data(path):
    try:
        return Path(path).is_file() and Path(path).stat().st_size > 0
    except OSError:
        return False


def _is_zstack_complete(zstack_dir, volume_shape_z):
    """Check if all z-stack slices already exist and are non-empty."""
    zstack_dir = Path(zstack_dir)
    if not zstack_dir.is_dir():
        return False
    for z in range(volume_shape_z):
        if not _zstack_slice_has_data(_zstack_slice_path(zstack_dir, z)):
            return False
    return True


def _find_completed_resume_json(out_dir, volume_shape):
    """Find a log_*.json in out_dir whose current_position marks completion."""
    done_position = [int(volume_shape[0]), 0, 0]
    for json_path, state in _iter_resume_json_states(out_dir):
        try:
            vs = _volume_end_from_state(state.get("volume_shape"))
            if tuple(vs) != tuple(volume_shape):
                continue
            if list(state.get("current_position", [])) == done_position:
                return json_path, state
        except Exception:
            continue
    return None, None


def run_zstack_assembly(args):
    """Reassemble heatmap chunks into per-z TIFF slices."""
    use_uint16 = getattr(args, "zstack_dtype", "float32") == "uint16"
    heatmap_source_dir, heatmap_dir = _resolve_heatmap_input_dirs(args)
    if not heatmap_dir.is_dir():
        raise FileNotFoundError(f"Heatmap directory not found: {heatmap_dir}")

    zstack_dir = _resolve_zstack_output_dir(args, use_uint16)
    zstack_dir.mkdir(parents=True, exist_ok=True)

    chunks = _discover_chunks(heatmap_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunk .tif files found in {heatmap_dir}")

    # Determine volume_shape and saving_size from resume JSON
    if args.zstack_resume_json:
        state = _load_resume_state(args.zstack_resume_json)
        volume_shape = _volume_end_from_state(state["volume_shape"])
        saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
    else:
        latest_json, state = _find_latest_auto_resume_json(heatmap_source_dir)
        if latest_json is not None:
            print(f"Auto-detected resume JSON: {latest_json}")
            volume_shape = _volume_end_from_state(state["volume_shape"])
            saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
        else:
            saving_size = _as_zyx_tuple(args.saving_size, "saving_size")
            volume_shape = _infer_volume_shape_from_chunks(chunks, saving_size)
            print(f"Warning: No resume JSON found. Inferred volume shape: {volume_shape}")

    dtype_label = "uint16 (0-100)" if use_uint16 else "float32 (0-1)"
    print(
        f"Z-stack assembly: volume_shape={volume_shape}, saving_size={saving_size}, "
        f"chunks found={len(chunks)}, dtype={dtype_label}, input={heatmap_dir}, output={zstack_dir}"
    )

    io_workers = max(1, getattr(args, "io_workers", 1))
    write_executor = ThreadPoolExecutor(max_workers=io_workers)
    pending_futures = []

    sz, sy, sx = saving_size
    pbar = tqdm(total=volume_shape[0], desc="z-stack assembly", unit="slice")
    for z_band_start in range(0, volume_shape[0], sz):
        z_band_end = min(z_band_start + sz, volume_shape[0])

        # Check if all slices in this band already exist (resume)
        all_exist = all(
            _zstack_slice_has_data(_zstack_slice_path(zstack_dir, z))
            for z in range(z_band_start, z_band_end)
        )
        if all_exist:
            pbar.update(z_band_end - z_band_start)
            continue

        # Collect chunk paths for this z-band (don't open all at once)
        band_chunk_paths = {}  # (y0, x0) -> Path
        for (cz, cy, cx), path in chunks.items():
            if cz == z_band_start:
                band_chunk_paths[(cy, cx)] = path

        for z in range(z_band_start, z_band_end):
            out_path = _zstack_slice_path(zstack_dir, z)
            if _zstack_slice_has_data(out_path):
                pbar.update(1)
                continue

            local_z = z - z_band_start
            yx_plane = np.zeros((volume_shape[1], volume_shape[2]), dtype=np.float32)

            # Open each chunk one at a time, read the page, close immediately
            for (cy, cx), cpath in band_chunk_paths.items():
                with tifffile.TiffFile(str(cpath)) as tf:
                    if local_z >= len(tf.pages):
                        continue
                    slice_2d = tf.pages[local_z].asarray()
                # Convert uint8 [0,255] back to float32 [0,1]
                slice_f32 = slice_2d.astype(np.float32) / 255.0
                # Clip to volume boundary (chunk may be padded beyond volume edge)
                copy_h = min(slice_f32.shape[0], volume_shape[1] - cy)
                copy_w = min(slice_f32.shape[1], volume_shape[2] - cx)
                yx_plane[cy : cy + copy_h, cx : cx + copy_w] = slice_f32[:copy_h, :copy_w]

            # Convert dtype if requested
            if use_uint16:
                # float32 [0,1] -> uint16 [0,100]
                yx_plane = np.clip(yx_plane * 100.0, 0, 100).astype(np.uint16)

            # Submit write to background thread; throttle to avoid unbounded queue
            def _write_slice(path, data):
                tifffile.imwrite(str(path), data)

            # Keep at most io_workers * 4 writes in flight
            if len(pending_futures) >= io_workers * 4:
                pending_futures[0].result()
                pending_futures.pop(0)
            pending_futures.append(write_executor.submit(_write_slice, out_path, yx_plane))
            pbar.update(1)

    # Wait for all writes to finish
    pbar.set_description("z-stack assembly (flushing writes)")
    for fut in pending_futures:
        fut.result()
    write_executor.shutdown(wait=True)
    pbar.close()
    print(f"Z-stack assembly complete. {volume_shape[0]} slices saved to {zstack_dir}.")


def _scan_zstack_slices(zstack_dir, volume_shape, use_uint16, *, delete_invalid=False):
    """Scan z-stack files without loading pixel data."""
    zstack_dir = Path(zstack_dir)
    expected_yx = (int(volume_shape[1]), int(volume_shape[2]))
    expected_dtype = np.dtype(np.uint16 if use_uint16 else np.float32)
    issues = {
        "missing": [],
        "zero": [],
        "invalid": [],
    }

    def mark_invalid(path, reason):
        issues["invalid"].append((path, reason))
        if delete_invalid:
            try:
                Path(path).unlink()
            except FileNotFoundError:
                pass

    pbar = tqdm(total=int(volume_shape[0]), desc="z-stack review", unit="slice")
    for z in range(int(volume_shape[0])):
        path = _zstack_slice_path(zstack_dir, z)
        if not path.exists():
            issues["missing"].append(path)
            pbar.update(1)
            continue

        try:
            size_bytes = path.stat().st_size
        except OSError as exc:
            mark_invalid(path, f"stat failed: {exc}")
            pbar.update(1)
            continue

        if size_bytes == 0:
            issues["zero"].append(path)
            if delete_invalid:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            pbar.update(1)
            continue

        try:
            with tifffile.TiffFile(str(path)) as tf:
                if len(tf.pages) < 1:
                    mark_invalid(path, "no TIFF pages")
                    pbar.update(1)
                    continue
                page = tf.pages[0]
                if tuple(page.shape) != expected_yx:
                    mark_invalid(path, f"shape {tuple(page.shape)} != {expected_yx}")
                    pbar.update(1)
                    continue
                if np.dtype(page.dtype) != expected_dtype:
                    mark_invalid(path, f"dtype {np.dtype(page.dtype)} != {expected_dtype}")
                    pbar.update(1)
                    continue
                data_ends = [
                    int(offset) + int(byte_count)
                    for offset, byte_count in zip(page.dataoffsets, page.databytecounts)
                ]
                if data_ends and max(data_ends) > size_bytes:
                    mark_invalid(
                        path,
                        f"truncated TIFF data: file has {size_bytes} bytes, needs {max(data_ends)}",
                    )
                    pbar.update(1)
                    continue
        except Exception as exc:
            mark_invalid(path, f"cannot open TIFF: {exc}")
        pbar.update(1)
    pbar.close()
    return issues


def _zstack_issue_count(issues):
    return sum(len(v) for v in issues.values())


def _print_zstack_review_issues(issues, *, prefix):
    print(
        f"{prefix}: missing={len(issues['missing'])}, "
        f"zero-byte={len(issues['zero'])}, invalid={len(issues['invalid'])}"
    )
    samples = []
    for key in ("missing", "zero"):
        samples.extend(str(path) for path in issues[key][:5])
    samples.extend(f"{path} ({reason})" for path, reason in issues["invalid"][:5])
    if samples:
        print("Sample problematic slices:")
        for sample in samples[:10]:
            print(f"  {sample}")


def run_zstack_review(args):
    """Review z-stack output and regenerate missing/zero/invalid slices from heatmap chunks."""
    use_uint16 = getattr(args, "zstack_dtype", "float32") == "uint16"
    _, heatmap_dir = _resolve_heatmap_input_dirs(args)
    if not heatmap_dir.is_dir():
        raise FileNotFoundError(f"Heatmap directory not found: {heatmap_dir}")

    chunks = _discover_chunks(heatmap_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunk .tif files found in {heatmap_dir}")

    volume_shape, saving_size, resume_json = _resolve_saved_heatmap_layout(args, chunks)
    zstack_dir = _resolve_zstack_output_dir(args, use_uint16)
    dtype_label = "uint16 (0-100)" if use_uint16 else "float32 (0-1)"
    print(
        f"Z-stack review: volume_shape={volume_shape}, saving_size={saving_size}, "
        f"dtype={dtype_label}, heatmap_input={heatmap_dir}, zstack={zstack_dir}"
    )
    if resume_json is not None:
        print(f"Using resume JSON: {resume_json}")

    issues = _scan_zstack_slices(zstack_dir, volume_shape, use_uint16, delete_invalid=True)
    repair_count = _zstack_issue_count(issues)
    _print_zstack_review_issues(issues, prefix="Initial z-stack scan")
    if repair_count == 0:
        print(f"Z-stack review complete. No repair needed for {zstack_dir}.")
        return

    print(f"Regenerating {repair_count} z-stack slice(s) from heatmap chunks...")
    run_zstack_assembly(args)

    remaining = _scan_zstack_slices(zstack_dir, volume_shape, use_uint16, delete_invalid=False)
    remaining_count = _zstack_issue_count(remaining)
    _print_zstack_review_issues(remaining, prefix="Post-repair z-stack scan")
    if remaining_count > 0:
        raise RuntimeError(
            f"Z-stack review repair incomplete: {remaining_count} problematic slice(s) remain in {zstack_dir}."
        )
    print(f"Z-stack review complete. Repaired {repair_count} slice(s) in {zstack_dir}.")


def _resolve_saved_heatmap_layout(args, chunks):
    """Resolve full volume shape and chunk size for saved heatmap chunks."""
    if args.zstack_resume_json:
        state = _load_resume_state(args.zstack_resume_json)
        volume_shape = _volume_end_from_state(state["volume_shape"])
        saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
        resume_json = str(args.zstack_resume_json)
    else:
        heatmap_source_dir, _ = _resolve_heatmap_input_dirs(args)
        latest_json, state = _find_latest_auto_resume_json(heatmap_source_dir)
        if latest_json is not None:
            print(f"Auto-detected resume JSON: {latest_json}")
            volume_shape = _volume_end_from_state(state["volume_shape"])
            saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
            resume_json = str(latest_json)
        else:
            saving_size = _as_zyx_tuple(args.saving_size, "saving_size")
            volume_shape = _infer_volume_shape_from_chunks(chunks, saving_size)
            resume_json = None
            print(f"Warning: No resume JSON found. Inferred volume shape: {volume_shape}")
    return volume_shape, saving_size, resume_json


def _heatmap_positive_mask(slice_2d, threshold):
    """Threshold a saved heatmap slice using probability threshold in [0, 1]."""
    arr = np.asarray(slice_2d)
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap slice, got shape {arr.shape}.")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype != np.uint8:
            raise ValueError(
                f"Expected saved heatmap chunks as uint8 [0,255], got {arr.dtype}. "
                "uint16 exports in this script are scaled to [0,100] and are not valid "
                "inputs for heatmap_counts or heatmap_density."
            )
        return arr > (float(threshold) * 255.0)
    return arr.astype(np.float32, copy=False) > float(threshold)


def _heatmap_count_threshold_dir_tag(threshold):
    return f"{float(threshold) * 100.0:.6g}"


def _heatmap_density_uint16_max():
    return int(np.iinfo(np.uint16).max)


def _heatmap_density_output_dirs(out_dir, tile_size, threshold, *, perpixel=False):
    tz, ty, tx = (int(v) for v in tile_size)
    tile_tag = f"{tz}_{ty}_{tx}"
    threshold_tag = _heatmap_count_threshold_dir_tag(threshold)
    value_max = _heatmap_density_uint16_max()
    out_dir = Path(out_dir)
    prefix = "pos_density_perpixel" if perpixel else "pos_density"
    tile_dir = out_dir / f"{prefix}_{threshold_tag}_tile_{value_max}" / tile_tag
    zstack_dir = out_dir / f"{prefix}_{threshold_tag}_zstack_{value_max}" / tile_tag
    return tile_dir, zstack_dir


def _heatmap_count_output_dirs(out_dir, tile_size, threshold):
    return _heatmap_density_output_dirs(out_dir, tile_size, threshold, perpixel=False)


def _heatmap_perpixel_output_dirs(out_dir, tile_size, threshold):
    return _heatmap_density_output_dirs(out_dir, tile_size, threshold, perpixel=True)


def _heatmap_tile_voxel_count(heatmap_tile_size):
    tile_z, tile_y, tile_x = (int(v) for v in heatmap_tile_size)
    return int(tile_z * tile_y * tile_x)


def _heatmap_counts_to_density_uint16(counts, heatmap_tile_size):
    counts = np.asarray(counts, dtype=np.float64)
    denominator = float(_heatmap_tile_voxel_count(heatmap_tile_size))
    value_max = float(_heatmap_density_uint16_max())
    density = counts / denominator * value_max
    return np.rint(np.clip(density, 0.0, value_max)).astype(np.uint16)


def _save_heatmap_tile_density_json(
    out_path,
    counts,
    *,
    heatmap_dir,
    resume_json,
    volume_shape,
    saving_size,
    heatmap_tile_size,
    threshold,
):
    counts = np.asarray(counts, dtype=np.uint64)
    density_uint16 = _heatmap_counts_to_density_uint16(counts, heatmap_tile_size)
    density_denominator_pixels = _heatmap_tile_voxel_count(heatmap_tile_size)
    max_tile_positive_pixels = int(counts.max()) if counts.size else 0
    max_density_ratio = float(max_tile_positive_pixels / density_denominator_pixels)
    value_max = _heatmap_density_uint16_max()
    payload = {
        "format": "heatmap_tile_positive_density_v2",
        "heatmap_dir": str(heatmap_dir),
        "resume_json": resume_json,
        "volume_shape": [int(v) for v in volume_shape],
        "saving_size": [int(v) for v in saving_size],
        "heatmap_tile_size": [int(v) for v in heatmap_tile_size],
        "tile_grid_shape": [int(v) for v in counts.shape],
        "threshold": float(threshold),
        "threshold_operator": ">",
        "value_kind": "positive_density_ratio_scaled_uint16",
        "value_dtype": "uint16",
        "value_range": [0, value_max],
        "density_scale": f"round(pos_pixels / density_denominator_pixels * {value_max})",
        "density_denominator_pixels": int(density_denominator_pixels),
        "density_uint16_flat_order": "C z-y-x",
        "density_uint16_flat": [int(v) for v in density_uint16.reshape(-1)],
        "total_positive_pixels": int(counts.sum()),
        "max_tile_positive_pixels": max_tile_positive_pixels,
        "max_tile_density_ratio": max_density_ratio,
        "max_stored_density_uint16": int(density_uint16.max()) if density_uint16.size else 0,
    }
    _save_resume_state(out_path, payload)


def _load_heatmap_tile_density_json(json_path):
    payload = _load_resume_state(json_path)
    grid_shape = tuple(int(v) for v in payload["tile_grid_shape"])
    payload_format = payload.get("format")
    if payload_format == "heatmap_tile_positive_density_v2":
        density = np.asarray(payload["density_uint16_flat"], dtype=np.uint16,).reshape(grid_shape)
        return payload, density
    if payload_format == "heatmap_tile_positive_density_v1":
        density = np.asarray(payload["density_percent_uint16_flat"], dtype=np.uint16,).reshape(
            grid_shape
        )
        return payload, density
    if payload_format == "heatmap_tile_positive_counts_v1":
        tile_size = tuple(int(v) for v in payload["heatmap_tile_size"])
        counts = np.asarray(payload["counts_flat"], dtype=np.uint64).reshape(grid_shape)
        density = _heatmap_counts_to_density_uint16(counts, tile_size)
        return payload, density
    raise ValueError(f"Unsupported heatmap density JSON format in {json_path}.")


def _make_tile_count_plane(counts_zyx, tile_yx, yx_shape, dtype):
    tile_y, tile_x = (int(v) for v in tile_yx)
    height, width = (int(v) for v in yx_shape)
    plane = np.zeros((height, width), dtype=dtype)
    for ty in range(counts_zyx.shape[0]):
        y0 = ty * tile_y
        y1 = min(y0 + tile_y, height)
        if y1 <= y0:
            continue
        for tx in range(counts_zyx.shape[1]):
            x0 = tx * tile_x
            x1 = min(x0 + tile_x, width)
            if x1 <= x0:
                continue
            plane[y0:y1, x0:x1] = counts_zyx[ty, tx]
    return plane


def _write_heatmap_count_tiff_from_json(json_path, tiff_path=None):
    payload, density = _load_heatmap_tile_density_json(json_path)
    volume_shape = tuple(int(v) for v in payload["volume_shape"])
    tile_size = tuple(int(v) for v in payload["heatmap_tile_size"])
    if tiff_path is None:
        tiff_path = Path(json_path).with_suffix(".tif")
    tiff_path = Path(tiff_path)
    tiff_path.parent.mkdir(parents=True, exist_ok=True)

    dtype = np.uint16
    nz, ny, nx = volume_shape
    tile_z, tile_y, tile_x = tile_size

    value_range = payload.get("value_range", [0, int(np.iinfo(np.uint16).max)])
    print(f"Writing blockwise heatmap-density TIFF: {tiff_path} dtype=uint16 range={value_range}")
    with tifffile.TiffWriter(str(tiff_path), bigtiff=True) as tif:
        pbar = tqdm(total=nz, desc="heatmap density tiff", unit="slice")
        last_tile_z = None
        plane = None
        for z in range(nz):
            curr_tile_z = min(z // tile_z, density.shape[0] - 1)
            if curr_tile_z != last_tile_z:
                plane = _make_tile_count_plane(
                    density[curr_tile_z], (tile_y, tile_x), (ny, nx), dtype,
                )
                last_tile_z = curr_tile_z
            tif.write(plane, photometric="minisblack")
            pbar.update(1)
        pbar.close()
    return tiff_path


def _write_heatmap_count_zstack_from_json(json_path, zstack_dir):
    payload, density = _load_heatmap_tile_density_json(json_path)
    volume_shape = tuple(int(v) for v in payload["volume_shape"])
    tile_size = tuple(int(v) for v in payload["heatmap_tile_size"])

    zstack_dir = Path(zstack_dir)
    zstack_dir.mkdir(parents=True, exist_ok=True)

    nz, ny, nx = volume_shape
    tile_z, tile_y, tile_x = tile_size
    dtype = np.uint16

    value_range = payload.get("value_range", [0, int(np.iinfo(np.uint16).max)])
    print(
        f"Writing blockwise heatmap-density z-stack: {zstack_dir} dtype=uint16 range={value_range}"
    )
    pbar = tqdm(total=nz, desc="heatmap density zstack", unit="slice")
    last_tile_z = None
    plane = None
    for z in range(nz):
        curr_tile_z = min(z // tile_z, density.shape[0] - 1)
        if curr_tile_z != last_tile_z:
            plane = _make_tile_count_plane(density[curr_tile_z], (tile_y, tile_x), (ny, nx), dtype,)
            last_tile_z = curr_tile_z
        out_path = zstack_dir / f"im_Z_{z:05d}.tiff"
        tifffile.imwrite(str(out_path), plane)
        pbar.update(1)
    pbar.close()
    return zstack_dir


def _centered_window_before_after(size):
    size = int(size)
    if size <= 0:
        raise ValueError(f"Centered window size must be positive, got {size}.")
    before = size // 2
    after = size - before - 1
    return before, after


def _heatmap_count_accumulator_dtype(heatmap_tile_size):
    voxel_count = _heatmap_tile_voxel_count(heatmap_tile_size)
    if voxel_count <= int(np.iinfo(np.uint32).max):
        return np.uint32
    return np.uint64


def _group_heatmap_chunks_by_z_start(chunks, saving_size, volume_shape):
    nz, ny, nx = (int(v) for v in volume_shape)
    sz = int(saving_size[0])
    by_z_start = defaultdict(list)
    z_start_for_slice = {}
    for (cz, cy, cx), path in sorted(chunks.items()):
        if cz >= nz or cy >= ny or cx >= nx:
            continue
        by_z_start[int(cz)].append((int(cy), int(cx), path))

    for cz in by_z_start:
        for z in range(cz, min(cz + sz, nz)):
            z_start_for_slice[int(z)] = int(cz)
    return by_z_start, z_start_for_slice


def _read_heatmap_positive_plane(
    source_z, chunks_by_z_start, z_start_for_slice, *, volume_shape, threshold,
):
    source_z = int(source_z)
    nz, ny, nx = (int(v) for v in volume_shape)
    if source_z < 0 or source_z >= nz:
        raise IndexError(f"z index {source_z} is out of bounds for volume shape {volume_shape}.")

    plane = np.zeros((ny, nx), dtype=bool)
    cz = z_start_for_slice.get(source_z)
    if cz is None:
        return plane

    local_z = source_z - cz
    for cy, cx, path in chunks_by_z_start.get(cz, []):
        with tifffile.TiffFile(str(path)) as tf:
            if local_z >= len(tf.pages):
                continue
            pos_slice = _heatmap_positive_mask(tf.pages[local_z].asarray(), threshold)

        y1 = min(cy + pos_slice.shape[0], ny)
        x1 = min(cx + pos_slice.shape[1], nx)
        if y1 <= cy or x1 <= cx:
            continue
        plane[cy:y1, cx:x1] |= pos_slice[: y1 - cy, : x1 - cx]
    return plane


def _centered_box_sum_axis(arr, window_size, axis, dtype):
    before, after = _centered_window_before_after(window_size)
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (before, after)
    padded = np.pad(arr, pad_width, mode="constant", constant_values=0)

    csum_shape = list(padded.shape)
    csum_shape[axis] += 1
    csum = np.empty(csum_shape, dtype=dtype)

    first = [slice(None)] * arr.ndim
    first[axis] = 0
    csum[tuple(first)] = 0

    rest = [slice(None)] * arr.ndim
    rest[axis] = slice(1, None)
    np.cumsum(padded, axis=axis, dtype=dtype, out=csum[tuple(rest)])

    n = arr.shape[axis]
    start = [slice(None)] * arr.ndim
    stop = [slice(None)] * arr.ndim
    start[axis] = slice(0, n)
    stop[axis] = slice(int(window_size), int(window_size) + n)

    out = csum[tuple(stop)].copy()
    out -= csum[tuple(start)]
    return out


def _centered_box_sum_2d(mask, tile_y, tile_x, dtype):
    x_counts = _centered_box_sum_axis(
        mask.astype(np.uint8, copy=False), tile_x, axis=1, dtype=dtype
    )
    return _centered_box_sum_axis(x_counts, tile_y, axis=0, dtype=dtype)


def _heatmap_positive_yx_counts_for_z(
    source_z,
    chunks_by_z_start,
    z_start_for_slice,
    *,
    volume_shape,
    threshold,
    tile_y,
    tile_x,
    dtype,
):
    pos_plane = _read_heatmap_positive_plane(
        source_z,
        chunks_by_z_start,
        z_start_for_slice,
        volume_shape=volume_shape,
        threshold=threshold,
    )
    positive_pixels = int(np.count_nonzero(pos_plane))
    yx_counts = _centered_box_sum_2d(pos_plane, tile_y, tile_x, dtype)
    return yx_counts, positive_pixels


def _heatmap_count_plane_to_density_uint16(count_plane, heatmap_tile_size, rows_per_block=256):
    count_plane = np.asarray(count_plane)
    out = np.empty(count_plane.shape, dtype=np.uint16)
    denominator = np.uint64(_heatmap_tile_voxel_count(heatmap_tile_size))
    value_max = np.uint64(_heatmap_density_uint16_max())
    half_denominator = denominator // np.uint64(2)

    for y0 in range(0, count_plane.shape[0], int(rows_per_block)):
        y1 = min(y0 + int(rows_per_block), count_plane.shape[0])
        scaled = count_plane[y0:y1].astype(np.uint64, copy=True)
        scaled *= value_max
        scaled += half_denominator
        scaled //= denominator
        out[y0:y1] = scaled.astype(np.uint16, copy=False)
    return out


def _heatmap_density_zstack_slice_path(zstack_dir, z):
    return Path(zstack_dir) / f"im_Z_{int(z):05d}.tiff"


def _is_valid_tiff_plane(path, expected_shape, expected_dtype):
    path = Path(path)
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        with tifffile.TiffFile(str(path)) as tf:
            if len(tf.pages) < 1:
                return False
            page = tf.pages[0]
            if tuple(int(v) for v in page.shape) != tuple(int(v) for v in expected_shape):
                return False
            if np.dtype(page.dtype) != np.dtype(expected_dtype):
                return False
    except Exception:
        return False
    return True


def _scan_heatmap_density_zstack(zstack_dir, volume_shape):
    nz, ny, nx = (int(v) for v in volume_shape)
    completed = np.zeros(nz, dtype=bool)
    existing_count = 0
    invalid_count = 0
    for z in range(nz):
        out_path = _heatmap_density_zstack_slice_path(zstack_dir, z)
        if not out_path.exists():
            continue
        existing_count += 1
        if _is_valid_tiff_plane(out_path, (ny, nx), np.uint16):
            completed[z] = True
        else:
            invalid_count += 1
    return completed, existing_count, invalid_count


def _first_missing_z(completed_slices):
    missing = np.flatnonzero(~np.asarray(completed_slices, dtype=bool))
    if missing.size == 0:
        return None
    return int(missing[0])


def _write_tiff_plane_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.{os.getpid()}{path.suffix}")
    try:
        tifffile.imwrite(str(tmp_path), data)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _is_complete_tiff_volume(tiff_path, volume_shape, expected_dtype=np.uint16):
    tiff_path = Path(tiff_path)
    if not tiff_path.exists() or tiff_path.stat().st_size <= 0:
        return False
    nz, ny, nx = (int(v) for v in volume_shape)
    try:
        with tifffile.TiffFile(str(tiff_path)) as tf:
            if len(tf.pages) != nz:
                return False
            if nz == 0:
                return True
            for page in (tf.pages[0], tf.pages[-1]):
                if tuple(int(v) for v in page.shape) != (ny, nx):
                    return False
                if np.dtype(page.dtype) != np.dtype(expected_dtype):
                    return False
    except Exception:
        return False
    return True


def _write_heatmap_perpixel_tiff_from_zstack(zstack_dir, tiff_path, volume_shape, *, force=False):
    tiff_path = Path(tiff_path)
    tiff_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and _is_complete_tiff_volume(tiff_path, volume_shape, np.uint16):
        print(f"Per-pixel heatmap-density BigTIFF already complete: {tiff_path}")
        return tiff_path

    nz, ny, nx = (int(v) for v in volume_shape)
    tmp_path = tiff_path.with_name(f".{tiff_path.stem}.tmp.{os.getpid()}{tiff_path.suffix}")
    try:
        print(f"Writing per-pixel heatmap-density BigTIFF from z-stack: {tiff_path}")
        with tifffile.TiffWriter(str(tmp_path), bigtiff=True) as tif:
            pbar = tqdm(total=nz, desc="heatmap perpixel density tiff", unit="slice")
            for z in range(nz):
                slice_path = _heatmap_density_zstack_slice_path(zstack_dir, z)
                plane = tifffile.imread(str(slice_path))
                plane = np.asarray(plane)
                if plane.shape != (ny, nx):
                    raise ValueError(
                        f"Invalid z-stack slice shape for {slice_path}: "
                        f"expected {(ny, nx)}, got {plane.shape}"
                    )
                if plane.dtype != np.uint16:
                    raise ValueError(
                        f"Invalid z-stack slice dtype for {slice_path}: "
                        f"expected uint16, got {plane.dtype}"
                    )
                tif.write(plane, photometric="minisblack")
                pbar.update(1)
            pbar.close()
        os.replace(tmp_path, tiff_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return tiff_path


def _save_heatmap_perpixel_density_json(
    out_path,
    *,
    heatmap_dir,
    resume_json,
    volume_shape,
    saving_size,
    heatmap_tile_size,
    threshold,
    output_tiff,
    output_zstack_dir,
    total_positive_pixels,
    max_window_positive_pixels,
    max_stored_density_uint16,
    statistics_complete=True,
    resume_info=None,
):
    density_denominator_pixels = _heatmap_tile_voxel_count(heatmap_tile_size)
    value_max = _heatmap_density_uint16_max()
    before_after = [_centered_window_before_after(v) for v in heatmap_tile_size]
    payload = {
        "format": "heatmap_perpixel_positive_density_v1",
        "heatmap_dir": str(heatmap_dir),
        "resume_json": resume_json,
        "volume_shape": [int(v) for v in volume_shape],
        "saving_size": [int(v) for v in saving_size],
        "heatmap_tile_size": [int(v) for v in heatmap_tile_size],
        "threshold": float(threshold),
        "threshold_operator": ">",
        "value_kind": "per_pixel_positive_density_ratio_scaled_uint16",
        "value_dtype": "uint16",
        "value_range": [0, value_max],
        "density_scale": f"round(pos_pixels_in_centered_window / density_denominator_pixels * {value_max})",
        "density_denominator_pixels": int(density_denominator_pixels),
        "window_alignment": {
            "mode": "centered",
            "outside_volume": "zero",
            "before_after_zyx": [[int(before), int(after)] for before, after in before_after],
        },
        "output_tiff": str(output_tiff) if output_tiff is not None else None,
        "output_zstack_dir": str(output_zstack_dir),
        "total_positive_pixels": int(total_positive_pixels),
        "max_window_positive_pixels": int(max_window_positive_pixels),
        "max_window_density_ratio": float(max_window_positive_pixels / density_denominator_pixels),
        "max_stored_density_uint16": int(max_stored_density_uint16),
        "statistics_complete": bool(statistics_complete),
    }
    if resume_info is not None:
        payload["resume"] = resume_info
    _save_resume_state(out_path, payload)


def run_heatmap_tile_counts(args):
    """Count positives per tile and save positive-density maps scaled to uint16 range."""
    _, heatmap_dir = _resolve_heatmap_input_dirs(args)
    if not heatmap_dir.is_dir():
        raise FileNotFoundError(f"Heatmap directory not found: {heatmap_dir}")
    if args.heatmap_tile_size is None:
        raise ValueError("--heatmap_tile_size z y x is required for heatmap_counts mode.")

    heatmap_tile_size = _as_zyx_tuple(args.heatmap_tile_size, "heatmap_tile_size")
    if any(v <= 0 for v in heatmap_tile_size):
        raise ValueError(f"heatmap_tile_size must be positive in all axes, got {heatmap_tile_size}")

    chunks = _discover_chunks(heatmap_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunk .tif files found in {heatmap_dir}")

    volume_shape, saving_size, resume_json = _resolve_saved_heatmap_layout(args, chunks)
    threshold = float(args.hm_threshold)
    grid_shape = tuple(
        (int(volume_shape[i]) + heatmap_tile_size[i] - 1) // heatmap_tile_size[i] for i in range(3)
    )
    counts = np.zeros(grid_shape, dtype=np.uint64)

    print(
        f"Heatmap tile counts: volume_shape={volume_shape}, saving_size={saving_size}, "
        f"heatmap_tile_size={heatmap_tile_size}, grid_shape={grid_shape}, "
        f"threshold>{threshold}, chunks found={len(chunks)}"
    )

    nz, ny, nx = volume_shape
    tile_z, tile_y, tile_x = heatmap_tile_size
    pbar = tqdm(total=len(chunks), desc="heatmap tile counts", unit="chunk")
    for (cz, cy, cx), path in sorted(chunks.items()):
        if cz >= nz or cy >= ny or cx >= nx:
            pbar.update(1)
            continue
        with tifffile.TiffFile(str(path)) as tf:
            max_pages = min(len(tf.pages), nz - cz)
            for local_z in range(max_pages):
                gz = cz + local_z
                tz = gz // tile_z
                pos_slice = _heatmap_positive_mask(tf.pages[local_z].asarray(), threshold)
                y1 = min(cy + pos_slice.shape[0], ny)
                x1 = min(cx + pos_slice.shape[1], nx)
                if y1 <= cy or x1 <= cx:
                    continue
                pos_slice = pos_slice[: y1 - cy, : x1 - cx]
                if not np.any(pos_slice):
                    continue

                ty0 = cy // tile_y
                ty1 = (y1 - 1) // tile_y + 1
                tx0 = cx // tile_x
                tx1 = (x1 - 1) // tile_x + 1
                for ty in range(ty0, ty1):
                    local_y0 = max(ty * tile_y, cy) - cy
                    local_y1 = min((ty + 1) * tile_y, y1) - cy
                    if local_y1 <= local_y0:
                        continue
                    for tx in range(tx0, tx1):
                        local_x0 = max(tx * tile_x, cx) - cx
                        local_x1 = min((tx + 1) * tile_x, x1) - cx
                        if local_x1 <= local_x0:
                            continue
                        counts[tz, ty, tx] += int(
                            np.count_nonzero(pos_slice[local_y0:local_y1, local_x0:local_x1])
                        )
        pbar.update(1)
    pbar.close()

    tile_dir, zstack_dir = _heatmap_count_output_dirs(args.out_dir, heatmap_tile_size, threshold)
    json_path = tile_dir / "pos_density.json"
    _save_heatmap_tile_density_json(
        json_path,
        counts,
        heatmap_dir=heatmap_dir,
        resume_json=resume_json,
        volume_shape=volume_shape,
        saving_size=saving_size,
        heatmap_tile_size=heatmap_tile_size,
        threshold=threshold,
    )
    density = _heatmap_counts_to_density_uint16(counts, heatmap_tile_size)
    print(
        f"Saved heatmap tile density to {json_path} "
        f"(total positives={int(counts.sum())}, "
        f"max tile positives={int(counts.max()) if counts.size else 0}, "
        f"max stored density={int(density.max()) if density.size else 0})."
    )

    if args.heatmap:
        tiff_path = tile_dir / "pos_density.tif"
        _write_heatmap_count_tiff_from_json(json_path, tiff_path)
        print(f"Saved blockwise heatmap-density TIFF to {tiff_path}.")
        _write_heatmap_count_zstack_from_json(json_path, zstack_dir)
        print(f"Saved blockwise heatmap-density z-stack to {zstack_dir}.")


def run_heatmap_perpixel_density(args):
    """Write per-pixel centered-window positive-density maps scaled to uint16 range."""
    _, heatmap_dir = _resolve_heatmap_input_dirs(args)
    if not heatmap_dir.is_dir():
        raise FileNotFoundError(f"Heatmap directory not found: {heatmap_dir}")
    if args.heatmap_tile_size is None:
        raise ValueError("--heatmap_tile_size z y x is required for heatmap_density mode.")

    heatmap_tile_size = _as_zyx_tuple(args.heatmap_tile_size, "heatmap_tile_size")
    if any(v <= 0 for v in heatmap_tile_size):
        raise ValueError(f"heatmap_tile_size must be positive in all axes, got {heatmap_tile_size}")

    chunks = _discover_chunks(heatmap_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunk .tif files found in {heatmap_dir}")

    volume_shape, saving_size, resume_json = _resolve_saved_heatmap_layout(args, chunks)
    threshold = float(args.hm_threshold)
    tile_z, tile_y, tile_x = heatmap_tile_size
    z_before, z_after = _centered_window_before_after(tile_z)
    dtype = _heatmap_count_accumulator_dtype(heatmap_tile_size)

    chunks_by_z_start, z_start_for_slice = _group_heatmap_chunks_by_z_start(
        chunks, saving_size, volume_shape,
    )

    tile_dir, zstack_dir = _heatmap_perpixel_output_dirs(args.out_dir, heatmap_tile_size, threshold)
    tile_dir.mkdir(parents=True, exist_ok=True)
    zstack_dir.mkdir(parents=True, exist_ok=True)
    tiff_path = tile_dir / "pos_density.tif" if args.heatmap else None
    json_path = tile_dir / "pos_density.json"
    nz, ny, nx = (int(v) for v in volume_shape)
    completed_slices, existing_count, invalid_count = _scan_heatmap_density_zstack(
        zstack_dir, volume_shape,
    )
    completed_count = int(np.count_nonzero(completed_slices))
    first_missing_z = _first_missing_z(completed_slices)

    print(
        f"Heatmap per-pixel density: volume_shape={volume_shape}, saving_size={saving_size}, "
        f"heatmap_tile_size={heatmap_tile_size}, threshold>{threshold}, chunks found={len(chunks)}, "
        f"output_zstack={zstack_dir}"
    )
    if existing_count > 0:
        print(
            f"Resume scan: found {completed_count}/{nz} valid z-stack slices in {zstack_dir} "
            f"({invalid_count} invalid/incomplete will be rewritten)."
        )
    if tiff_path is not None:
        print(
            f"Will write/reuse per-pixel heatmap-density BigTIFF after z-stack completion: {tiff_path}"
        )

    if first_missing_z is None:
        print(f"Per-pixel heatmap density z-stack already complete at {zstack_dir}.")
        if tiff_path is not None:
            _write_heatmap_perpixel_tiff_from_zstack(zstack_dir, tiff_path, volume_shape)
        if json_path.exists():
            print(f"Metadata already exists at {json_path}.")
        else:
            print(
                f"Metadata {json_path} does not exist; leaving z-stack outputs unchanged "
                "to avoid recomputing already-complete slices."
            )
        return

    running_counts = np.zeros((ny, nx), dtype=dtype)
    start_source_z = max(0, first_missing_z - z_before)
    next_source_z = start_source_z
    oldest_source_z = start_source_z
    total_positive_pixels = 0
    max_window_positive_pixels = 0
    max_stored_density_uint16 = 0
    skipped_existing_after_resume = 0

    io_workers = max(1, getattr(args, "io_workers", 1))
    write_executor = ThreadPoolExecutor(max_workers=io_workers)
    pending_futures = []

    def _write_slice(path, data):
        _write_tiff_plane_atomic(path, data)

    try:
        pbar = tqdm(total=nz, desc="heatmap perpixel density", unit="slice")
        pbar.update(first_missing_z)
        for z in range(first_missing_z, nz):
            desired_min_z = max(0, z - z_before)
            desired_max_z = min(nz - 1, z + z_after)

            while next_source_z <= desired_max_z:
                yx_counts, positive_pixels = _heatmap_positive_yx_counts_for_z(
                    next_source_z,
                    chunks_by_z_start,
                    z_start_for_slice,
                    volume_shape=volume_shape,
                    threshold=threshold,
                    tile_y=tile_y,
                    tile_x=tile_x,
                    dtype=dtype,
                )
                running_counts += yx_counts
                total_positive_pixels += positive_pixels
                next_source_z += 1

            while oldest_source_z < desired_min_z:
                yx_counts, _ = _heatmap_positive_yx_counts_for_z(
                    oldest_source_z,
                    chunks_by_z_start,
                    z_start_for_slice,
                    volume_shape=volume_shape,
                    threshold=threshold,
                    tile_y=tile_y,
                    tile_x=tile_x,
                    dtype=dtype,
                )
                running_counts -= yx_counts
                oldest_source_z += 1

            if running_counts.size:
                max_window_positive_pixels = max(
                    max_window_positive_pixels, int(running_counts.max())
                )
            density_plane = _heatmap_count_plane_to_density_uint16(
                running_counts, heatmap_tile_size
            )
            if density_plane.size:
                max_stored_density_uint16 = max(max_stored_density_uint16, int(density_plane.max()))

            out_path = _heatmap_density_zstack_slice_path(zstack_dir, z)
            if completed_slices[z]:
                skipped_existing_after_resume += 1
            else:
                if len(pending_futures) >= io_workers * 4:
                    pending_futures[0].result()
                    pending_futures.pop(0)
                pending_futures.append(write_executor.submit(_write_slice, out_path, density_plane))
            pbar.update(1)

        pbar.set_description("heatmap perpixel density (flushing writes)")
        for fut in pending_futures:
            fut.result()
        pbar.close()
    finally:
        write_executor.shutdown(wait=True)

    final_completed_slices, _, final_invalid_count = _scan_heatmap_density_zstack(
        zstack_dir, volume_shape,
    )
    final_completed_count = int(np.count_nonzero(final_completed_slices))
    if final_completed_count != nz:
        raise RuntimeError(
            f"Heatmap density z-stack incomplete after resume: "
            f"{final_completed_count}/{nz} valid slices, {final_invalid_count} invalid/incomplete."
        )

    if tiff_path is not None:
        _write_heatmap_perpixel_tiff_from_zstack(zstack_dir, tiff_path, volume_shape, force=True)

    statistics_complete = first_missing_z == 0
    resume_info = {
        "mode": "zstack_file_scan",
        "valid_zstack_slices_at_start": int(completed_count),
        "existing_zstack_files_at_start": int(existing_count),
        "invalid_zstack_files_at_start": int(invalid_count),
        "resume_start_z": int(first_missing_z),
        "skipped_valid_zstack_slices_after_resume_start": int(skipped_existing_after_resume),
        "statistics_complete": bool(statistics_complete),
    }
    _save_heatmap_perpixel_density_json(
        json_path,
        heatmap_dir=heatmap_dir,
        resume_json=resume_json,
        volume_shape=volume_shape,
        saving_size=saving_size,
        heatmap_tile_size=heatmap_tile_size,
        threshold=threshold,
        output_tiff=tiff_path,
        output_zstack_dir=zstack_dir,
        total_positive_pixels=total_positive_pixels,
        max_window_positive_pixels=max_window_positive_pixels,
        max_stored_density_uint16=max_stored_density_uint16,
        statistics_complete=statistics_complete,
        resume_info=resume_info,
    )
    print(
        f"Saved per-pixel heatmap density z-stack to {zstack_dir} and metadata to {json_path} "
        f"(total positives={total_positive_pixels}, "
        f"max window positives={max_window_positive_pixels}, "
        f"max stored density={max_stored_density_uint16})."
    )
    if not statistics_complete:
        print(
            "Metadata statistics cover the resumed computation only; "
            "existing z-stack slices before the resume point were not recomputed."
        )
    if tiff_path is not None:
        print(f"Saved per-pixel heatmap-density TIFF to {tiff_path}.")


def _convert_raw_slice_dtype(slice_2d, use_uint16):
    if use_uint16:
        if np.issubdtype(slice_2d.dtype, np.floating):
            slice_f32 = np.asarray(slice_2d, dtype=np.float32)
            # For normalized float data, expand to full uint16 range. Otherwise preserve raw values.
            if slice_f32.size > 0:
                smin = float(np.nanmin(slice_f32))
                smax = float(np.nanmax(slice_f32))
            else:
                smin = 0.0
                smax = 0.0
            if 0.0 <= smin and smax <= 1.0:
                slice_f32 = slice_f32 * 65535.0
            return np.clip(slice_f32, 0.0, 65535.0).astype(np.uint16)
        return np.clip(np.asarray(slice_2d), 0, np.iinfo(np.uint16).max).astype(np.uint16)
    return np.asarray(slice_2d, dtype=np.float32)


def run_pretif_to_zstack(args):
    """Convert a raw pretif/tif volume into per-z TIFF slices."""
    if not args.data_path:
        raise ValueError("--data_path is required for pretif2zstack mode.")

    use_uint16 = getattr(args, "zstack_dtype", "float32") == "uint16"
    volume = _open_volume_reader(args.data_path)
    volume_shape = _get_volume_shape_zyx(volume)

    if args.zstack_out_dir:
        zstack_dir = Path(args.zstack_out_dir)
    else:
        zstack_dir = Path(args.out_dir) / ("raw_zstack_u16" if use_uint16 else "raw_zstack")
    zstack_dir.mkdir(parents=True, exist_ok=True)

    dtype_label = "uint16" if use_uint16 else "float32"
    io_workers = max(1, getattr(args, "io_workers", 1))
    write_executor = ThreadPoolExecutor(max_workers=io_workers)
    pending_futures = []

    print(
        f"Raw z-stack export: volume_shape={volume_shape}, dtype={dtype_label}, "
        f"input={args.data_path}, output={zstack_dir}"
    )

    def _write_slice(path, data):
        tifffile.imwrite(str(path), data)

    pbar = tqdm(total=volume_shape[0], desc="pretif2zstack", unit="slice")
    for z in range(volume_shape[0]):
        out_path = zstack_dir / f"im_Z_{z:05d}.tiff"
        if out_path.exists():
            pbar.update(1)
            continue

        slice_2d = _read_z_slice(volume, z, volume_shape)
        out_data = _convert_raw_slice_dtype(slice_2d, use_uint16)

        if len(pending_futures) >= io_workers * 4:
            pending_futures[0].result()
            pending_futures.pop(0)
        pending_futures.append(write_executor.submit(_write_slice, out_path, out_data))
        pbar.update(1)

    pbar.set_description("pretif2zstack (flushing writes)")
    for fut in pending_futures:
        fut.result()
    write_executor.shutdown(wait=True)
    pbar.close()
    print(f"Raw z-stack export complete. {volume_shape[0]} slices saved to {zstack_dir}.")


_TIFF_SUFFIXES = {".tif", ".tiff"}


_MULTI_CHANNEL_RE = re.compile(r"(?:^|_)C(\d+)(?:_|$)")


def _parse_z_index_from_tiff_name(path):
    stem = Path(path).stem
    z_match = re.search(r"(?:^|[_-])[zZ][_-]?(\d+)(?=$|[_-])", stem)
    if z_match is not None:
        return int(z_match.group(1))

    numbers = re.findall(r"\d+", stem)
    if not numbers:
        raise ValueError(f"Could not infer z index from TIFF filename: {path}")
    return int(numbers[-1])


def _discover_tiff_slices(indir):
    indir = Path(indir)
    if not indir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {indir}")

    tiff_paths = sorted(
        p for p in indir.iterdir() if p.is_file() and p.suffix.lower() in _TIFF_SUFFIXES
    )
    if not tiff_paths:
        raise FileNotFoundError(f"No .tif/.tiff files found in {indir}")

    seen = {}
    slices = []
    for path in tiff_paths:
        z_index = _parse_z_index_from_tiff_name(path)
        if z_index in seen:
            raise ValueError(
                f"Duplicate z index {z_index} in {indir}: " f"{seen[z_index].name} and {path.name}"
            )
        seen[z_index] = path
        slices.append((z_index, path))
    return sorted(slices, key=lambda item: (item[0], item[1].name))


def _next_multi_channel_index(multi_channel_dir):
    if not multi_channel_dir.is_dir():
        return 0

    max_channel_index = None
    for path in multi_channel_dir.iterdir():
        if not path.is_file() or path.suffix.lower() not in _TIFF_SUFFIXES:
            continue
        match = _MULTI_CHANNEL_RE.search(path.stem)
        if match is None:
            continue
        channel_index = int(match.group(1))
        if max_channel_index is None or channel_index > max_channel_index:
            max_channel_index = channel_index
    if max_channel_index is None:
        return 0
    return max_channel_index + 1


def _update_multi_channel_log(log_path, channel_to_indir, channel_z_ranges=None):
    existing_log = {}
    if log_path.exists():
        with open(log_path, "r") as f:
            existing_log = json.load(f)
        if not isinstance(existing_log, dict):
            raise ValueError(f"Expected {log_path} to contain a JSON object.")

    updated_log = {str(k): v for k, v in existing_log.items()}
    for channel_index, indir in channel_to_indir.items():
        updated_log[str(channel_index)] = str(indir)
    if channel_z_ranges:
        z_ranges = existing_log.get("_dense_z_index_source_ranges", {})
        if not isinstance(z_ranges, dict):
            z_ranges = {}
        for channel_index, source_range in channel_z_ranges.items():
            z_ranges[str(channel_index)] = source_range
        updated_log["_dense_z_index_source_ranges"] = z_ranges

    with open(log_path, "w") as f:
        json.dump(updated_log, f, indent=2, sort_keys=True)
        f.write("\n")


def run_merge_channels(args):
    """Copy per-channel z-stack TIFFs into one multi-channel folder."""
    if not args.indirs:
        raise ValueError("--indirs dir0 dir1 ... is required for merge_channels mode.")

    out_folder = args.out_folder if args.out_folder is not None else "multi_channel"
    multi_channel_dir = Path(args.out_dir) / out_folder
    channel_offset = _next_multi_channel_index(multi_channel_dir)
    multi_channel_dir.mkdir(parents=True, exist_ok=True)

    copy_jobs = []
    channel_counts = []
    channel_to_indir = {}
    channel_z_ranges = {}
    for channel_index, indir_arg in enumerate(args.indirs):
        output_channel_index = channel_offset + channel_index
        indir = Path(indir_arg)
        slices = _discover_tiff_slices(indir)
        source_z_indices = [int(z_index) for z_index, _ in slices]
        if len(source_z_indices) >= 2:
            source_steps = sorted(set(np.diff(source_z_indices).astype(int).tolist()))
        else:
            source_steps = []
        channel_counts.append(
            (output_channel_index, indir, len(slices), source_z_indices, source_steps)
        )
        channel_to_indir[output_channel_index] = str(indir)
        channel_z_ranges[output_channel_index] = {
            "source_first_z": int(source_z_indices[0]) if source_z_indices else None,
            "source_last_z": int(source_z_indices[-1]) if source_z_indices else None,
            "source_unique_steps": [int(v) for v in source_steps],
            "output_first_z": 0,
            "output_last_z": len(slices) - 1,
            "output_step": 1,
        }
        for output_z_index, (_, src_path) in enumerate(slices):
            dst_path = multi_channel_dir / f"im_C{output_channel_index}_Z_{output_z_index:05d}.tiff"
            copy_jobs.append((src_path, dst_path))

    print(
        f"Merge channels: channels={len(args.indirs)}, channel_offset={channel_offset}, "
        f"total_slices={len(copy_jobs)}, output={multi_channel_dir}"
    )
    for channel_index, indir, count, source_z_indices, source_steps in channel_counts:
        source_first = source_z_indices[0] if source_z_indices else None
        source_last = source_z_indices[-1] if source_z_indices else None
        print(
            f"  C{channel_index}: {count} TIFFs from {indir}; "
            f"source_z={source_first}..{source_last} steps={source_steps or 'n/a'} "
            f"-> output_z=0..{count - 1} step=1"
        )

    def _copy_tiff(src_path, dst_path):
        if dst_path.exists() and os.path.samefile(src_path, dst_path):
            return
        with open(src_path, "rb") as src, open(dst_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)

    io_workers = max(1, getattr(args, "io_workers", 1))
    write_executor = ThreadPoolExecutor(max_workers=io_workers)
    pending_futures = []

    pbar = tqdm(total=len(copy_jobs), desc="merge_channels", unit="slice")
    for src_path, dst_path in copy_jobs:
        if len(pending_futures) >= io_workers * 4:
            pending_futures[0].result()
            pending_futures.pop(0)
            pbar.update(1)
        pending_futures.append(write_executor.submit(_copy_tiff, src_path, dst_path))

    pbar.set_description("merge_channels (flushing writes)")
    for fut in pending_futures:
        fut.result()
        pbar.update(1)
    write_executor.shutdown(wait=True)
    log_path = multi_channel_dir / "log.json"
    _update_multi_channel_log(log_path, channel_to_indir, channel_z_ranges)
    pbar.close()
    print(f"Merge channels complete. {len(copy_jobs)} TIFFs saved to {multi_channel_dir}.")
    print(f"Channel log saved to {log_path}.")


def run_ims_export(args):
    """Export heatmap chunks to a single Imaris .ims file (uint16, 0-100) via h5py."""
    import h5py

    heatmap_source_dir, heatmap_dir = _resolve_heatmap_input_dirs(args)
    if not heatmap_dir.is_dir():
        raise FileNotFoundError(f"Heatmap directory not found: {heatmap_dir}")

    ims_output = Path(args.ims_output) if args.ims_output else Path(args.out_dir) / "prediction.ims"

    chunks = _discover_chunks(heatmap_dir)
    if not chunks:
        raise FileNotFoundError(f"No chunk .tif files found in {heatmap_dir}")

    # Determine volume_shape and saving_size from resume JSON
    if args.zstack_resume_json:
        state = _load_resume_state(args.zstack_resume_json)
        volume_shape = _volume_end_from_state(state["volume_shape"])
        saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
    else:
        latest_json, state = _find_latest_auto_resume_json(heatmap_source_dir)
        if latest_json is not None:
            print(f"Auto-detected resume JSON: {latest_json}")
            volume_shape = _volume_end_from_state(state["volume_shape"])
            saving_size = _as_zyx_tuple(state["saving_size"], "saving_size")
        else:
            saving_size = _as_zyx_tuple(args.saving_size, "saving_size")
            volume_shape = _infer_volume_shape_from_chunks(chunks, saving_size)
            print(f"Warning: No resume JSON found. Inferred volume shape: {volume_shape}")

    nz, ny, nx = volume_shape
    voxel_x, voxel_y, voxel_z = args.voxel_size
    print(
        f"IMS export: volume_shape=({nz}, {ny}, {nx}), "
        f"voxel_size=({voxel_x}, {voxel_y}, {voxel_z}) um, "
        f"chunks={len(chunks)}, output={ims_output}"
    )

    # Choose chunk shape for HDF5 — one z-slice, tile Y/X for efficient access
    h5_chunk = (1, min(256, ny), min(256, nx))

    import datetime as _dt

    now_str = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.000")

    with h5py.File(str(ims_output), "w") as f:
        # -- Root attributes Imaris checks to recognise the file --
        def _sa(obj, k, v):
            """Write a fixed-length ASCII attribute (H5T_C_S1) compatible with Imaris."""
            obj.attrs.create(k, data=np.bytes_(str(v)))

        _sa(f, "DataSetDirectoryName", "DataSet")
        _sa(f, "DataSetInfoDirectoryName", "DataSetInfo")
        _sa(f, "ImarisDataSet", "ImarisDataSet")
        _sa(f, "ImarisVersion", "5.5.0")
        _sa(f, "ThumbnailDirectoryName", "Thumbnail")

        # -- Thumbnail group (required; can be empty) --
        f.create_group("Thumbnail")

        # -- DataSet/ResolutionLevel 0/TimePoint 0/Channel 0 --
        rl_grp = f.create_group("DataSet/ResolutionLevel 0")
        tp_grp = rl_grp.create_group("TimePoint 0")
        ch_grp = tp_grp.create_group("Channel 0")

        ds = ch_grp.create_dataset(
            "Data",
            shape=(nz, ny, nx),
            dtype=np.uint16,
            chunks=h5_chunk,
            compression="gzip",
            compression_opts=2,
        )
        # Attributes Imaris uses for correct display
        _sa(ds, "ImageSizeX", nx)
        _sa(ds, "ImageSizeY", ny)
        _sa(ds, "ImageSizeZ", nz)
        _sa(ds, "HistogramMin", "0")
        _sa(ds, "HistogramMax", "100")

        # Histogram placeholder
        ch_grp.create_dataset("Histogram", data=np.zeros(256, dtype=np.uint64))

        # -- DataSetInfo/Image --
        img_grp = f.create_group("DataSetInfo/Image")
        for k, v in [
            ("X", str(nx)),
            ("Y", str(ny)),
            ("Z", str(nz)),
            ("Noc", "1"),
            ("Unit", "um"),
            ("Description", ""),
            ("RecordLength", "0"),
            ("ExtMin0", "0.000000"),
            ("ExtMin1", "0.000000"),
            ("ExtMin2", "0.000000"),
            ("ExtMax0", "{:.6f}".format(nx * voxel_x)),
            ("ExtMax1", "{:.6f}".format(ny * voxel_y)),
            ("ExtMax2", "{:.6f}".format(nz * voxel_z)),
        ]:
            _sa(img_grp, k, v)

        # -- DataSetInfo/Channel 0 --
        ch_info = f.create_group("DataSetInfo/Channel 0")
        for k, v in [
            ("Name", "Prediction"),
            ("Color", "1.000 1.000 1.000"),
            ("ColorMode", "BaseColor"),
            ("ColorRange", "0.000 100.000"),
            ("GammaCorrection", "1"),
        ]:
            _sa(ch_info, k, v)

        # -- DataSetInfo/TimeInfo --
        ti_grp = f.create_group("DataSetInfo/TimeInfo")
        _sa(ti_grp, "DatasetTimePoints", "1")
        _sa(ti_grp, "FileTimePoints", "1")
        _sa(ti_grp, "TimePoint1", now_str)  # 1-indexed

        # -- Write data slice by slice --
        sz, sy, sx = saving_size
        pbar = tqdm(total=nz, desc="IMS export", unit="slice")
        for z_band_start in range(0, nz, sz):
            z_band_end = min(z_band_start + sz, nz)

            band_chunk_paths = {}
            for (cz, cy, cx), path in chunks.items():
                if cz == z_band_start:
                    band_chunk_paths[(cy, cx)] = path

            for z in range(z_band_start, z_band_end):
                local_z = z - z_band_start
                yx_plane = np.zeros((ny, nx), dtype=np.float32)

                for (cy, cx), cpath in band_chunk_paths.items():
                    with tifffile.TiffFile(str(cpath)) as tf:
                        if local_z >= len(tf.pages):
                            continue
                        slice_2d = tf.pages[local_z].asarray()
                    slice_f32 = slice_2d.astype(np.float32) / 255.0
                    copy_h = min(slice_f32.shape[0], ny - cy)
                    copy_w = min(slice_f32.shape[1], nx - cx)
                    yx_plane[cy : cy + copy_h, cx : cx + copy_w] = slice_f32[:copy_h, :copy_w]

                # float32 [0,1] -> uint16 [0,100]
                yx_u16 = np.clip(yx_plane * 100.0, 0, 100).astype(np.uint16)
                ds[z, :, :] = yx_u16
                pbar.update(1)

        pbar.close()

    print(f"IMS export complete: {ims_output}")


def _collect_patch_specs(z0, y0, x0, z1, y1, x1, volume_shape, inner_stride, overlap):
    """Collect global-grid patches whose valid write region intersects this saved chunk."""
    specs = []
    z_starts = _global_write_starts_for_chunk(z0, z1, volume_shape[0], inner_stride[0])
    y_starts = _global_write_starts_for_chunk(y0, y1, volume_shape[1], inner_stride[1])
    x_starts = _global_write_starts_for_chunk(x0, x1, volume_shape[2], inner_stride[2])
    for wz in z_starts:
        for wy in y_starts:
            for wx in x_starts:
                patch_start = (wz - overlap[0], wy - overlap[1], wx - overlap[2])
                write_shape = (
                    min(wz + inner_stride[0], volume_shape[0]) - wz,
                    min(wy + inner_stride[1], volume_shape[1]) - wy,
                    min(wx + inner_stride[2], volume_shape[2]) - wx,
                )
                specs.append((wz, wy, wx, patch_start, write_shape))
    return specs


def _scatter_hm_to_chunk(
    hm_patches, specs, z0, y0, x0, z1, y1, x1, overlap, inner_stride, input_size, saving_size
):
    """Scatter heatmap patches into the chunk buffer via np.maximum."""
    pred_hm_chunk = np.zeros(saving_size, dtype=np.float32)
    for hm_patch, (wz, wy, wx, _, write_shape) in zip(hm_patches, specs):
        dz_full, dy_full, dx_full = (int(v) for v in write_shape)
        iz0 = max(wz, z0)
        iy0 = max(wy, y0)
        ix0 = max(wx, x0)
        iz1 = min(wz + dz_full, z1)
        iy1 = min(wy + dy_full, y1)
        ix1 = min(wx + dx_full, x1)
        if iz1 <= iz0 or iy1 <= iy0 or ix1 <= ix0:
            continue
        src_z0 = overlap[0] + (iz0 - wz)
        src_y0 = overlap[1] + (iy0 - wy)
        src_x0 = overlap[2] + (ix0 - wx)
        dz = iz1 - iz0
        dy = iy1 - iy0
        dx = ix1 - ix0
        src = hm_patch[
            src_z0 : src_z0 + dz, src_y0 : src_y0 + dy, src_x0 : src_x0 + dx,
        ]
        dz0, dy0, dx0 = iz0 - z0, iy0 - y0, ix0 - x0
        dst = pred_hm_chunk[dz0 : dz0 + dz, dy0 : dy0 + dy, dx0 : dx0 + dx]
        np.maximum(dst, src, out=dst)
    return pred_hm_chunk


def _prefetch_patches(
    volume, volume_shape, specs, input_size, local_normalize, batch_size, prefetch_workers
):
    """Generator yielding (batch_specs, batch_np[B,1,Z,Y,X])."""

    def _load_one(spec):
        patch_start = spec[3]
        patch_np = _read_patch_with_padding(volume, volume_shape, patch_start, input_size)
        patch_np = np.expand_dims(patch_np, axis=0)  # [1, Z, Y, X]
        if local_normalize:
            patch_np = normalize_by_percentile(patch_np, 1, 99)
        return patch_np

    for b_start in range(0, len(specs), batch_size):
        b_end = min(b_start + batch_size, len(specs))
        batch_specs = specs[b_start:b_end]

        if prefetch_workers > 1 and len(batch_specs) > 1:
            with ThreadPoolExecutor(max_workers=min(prefetch_workers, len(batch_specs))) as ex:
                patches = list(ex.map(_load_one, batch_specs))
        else:
            patches = [_load_one(s) for s in batch_specs]

        batch_np = np.stack(patches, axis=0)  # [B, 1, Z, Y, X]
        yield batch_specs, batch_np


def _write_chunk_work(
    heatmap_dir,
    pred_mip_dir,
    z0,
    y0,
    x0,
    pred_hm_chunk,
    volume,
    volume_shape,
    saving_size,
    hm_threshold,
):
    """Background worker: write chunk .tif and MIP previews."""
    write_start_time = time.time()
    hm_out_path = heatmap_dir / f"z{z0}_y{y0}_x{x0}.tif"
    pred_hm_u8 = np.clip(pred_hm_chunk, 0.0, 1.0)
    pred_hm_u8 = (pred_hm_u8 * 255.0).astype(np.uint8)
    tifffile.imwrite(str(hm_out_path), pred_hm_u8, photometric="minisblack")

    mip_head_path, mip_tail_path = _save_chunk_mip_preview(
        volume=volume,
        volume_shape=volume_shape,
        chunk_start_zyx=(z0, y0, x0),
        saving_size=saving_size,
        pred_hm_chunk=pred_hm_chunk,
        hm_threshold=hm_threshold,
        pred_mip_dir=pred_mip_dir,
        z_vis=64,
    )
    num_pos = int(np.count_nonzero(pred_hm_chunk > hm_threshold))
    write_time_seconds = time.time() - write_start_time
    return hm_out_path, mip_head_path, mip_tail_path, num_pos, write_time_seconds


def _save_chunk_mip_preview(
    volume,
    volume_shape,
    chunk_start_zyx,
    saving_size,
    pred_hm_chunk,
    hm_threshold,
    pred_mip_dir,
    z_vis=64,
):
    z0, y0, x0 = (int(v) for v in chunk_start_zyx)
    z_vis = int(max(1, min(z_vis, int(saving_size[0]))))
    sy, sx = int(saving_size[1]), int(saving_size[2])
    pred_arr = np.asarray(pred_hm_chunk, dtype=np.float32)

    raw_head = _read_patch_with_padding(volume, volume_shape, (z0, y0, x0), (z_vis, sy, sx),)
    raw_tail = _read_patch_with_padding(
        volume, volume_shape, (z0 + int(saving_size[0]) - z_vis, y0, x0), (z_vis, sy, sx),
    )
    raw_head_mip = (
        raw_head.max(axis=0) if raw_head.size > 0 else np.zeros((sy, sx), dtype=np.float32)
    )
    raw_tail_mip = (
        raw_tail.max(axis=0) if raw_tail.size > 0 else np.zeros((sy, sx), dtype=np.float32)
    )
    mask_head_mip = (pred_arr[:z_vis] > float(hm_threshold)).max(axis=0).astype(np.uint8)
    mask_tail_mip = (pred_arr[-z_vis:] > float(hm_threshold)).max(axis=0).astype(np.uint8)

    def _plot_pair(raw_mip, mask_mip, title_suffix, out_path):
        raw_mip = raw_mip.astype(np.float32, copy=False)
        if raw_mip.size > 0:
            lo, hi = np.percentile(raw_mip, (1, 99.8))
            if hi <= lo:
                hi = lo + 1e-6
        else:
            lo, hi = 0.0, 1.0

        fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=150)
        axes[0].imshow(raw_mip, cmap="gray", vmin=lo, vmax=hi)
        axes[0].set_title(f"Raw MIP {title_suffix}")
        axes[0].axis("off")

        axes[1].imshow(mask_mip, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title(f"Mask MIP {title_suffix}")
        axes[1].axis("off")

        fig.tight_layout(pad=0.2)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)

    pred_mip_dir = Path(pred_mip_dir)
    pred_mip_dir.mkdir(parents=True, exist_ok=True)
    head_out_path = pred_mip_dir / f"z{z0}_y{y0}_x{x0}.png"
    tail_out_path = pred_mip_dir / f"z{z0}_y{y0}_x{x0}_last.png"
    _plot_pair(raw_head_mip, mask_head_mip, f"z[0:{z_vis}]", head_out_path)
    _plot_pair(raw_tail_mip, mask_tail_mip, f"z[-{z_vis}:]", tail_out_path)
    return head_out_path, tail_out_path


def _load_single_hm_model(args, device):
    model_arch = args.model_arch
    model_name = args.model
    constructor = models_mae_axon_hm.__dict__.get(model_arch)
    if not str(model_arch).startswith("mae_vit_") or not callable(constructor):
        raise ValueError("Unsupported neurite model architecture: " + str(model_arch))
    model = constructor()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Loading model `{model_arch}` ({model_name}) on {device}: "
        f"total_params={total_params:,} trainable_params={trainable_params:,}"
    )
    model.to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model_name, model


def _build_resume_state(
    volume_shape,
    saving_size,
    model_name,
    hm_threshold,
    current_position,
    *,
    resume_kind="global",
    distributed_metadata=None,
    shard_complete=False,
    stats=None,
    chunks=None,
):
    state = {
        "resume_kind": resume_kind,
        "volume_shape": [
            [0, 0, 0],
            [int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2])],
        ],
        "saving_size": [int(saving_size[0]), int(saving_size[1]), int(saving_size[2])],
        "model": model_name,
        "hm_threshold": float(hm_threshold),
        "current_position": [int(v) for v in current_position] if current_position else [],
        "stats": {} if stats is None else stats,
        "chunks": {} if chunks is None else dict(chunks),
    }
    if distributed_metadata is not None:
        state["distributed"] = distributed_metadata
    if resume_kind == "rank_shard":
        state["shard_complete"] = bool(shard_complete)
    return _refresh_resume_time_stats(state)


def _finalize_sharded_resume(
    canonical_resume_path, ctx, volume_shape, saving_size, model_name, hm_threshold
):
    merged_stats = {}
    merged_chunks = {}
    rank_resume_files = []
    completed_ranks = []
    for rank in range(int(ctx["world_size"])):
        rank_resume_path = _rank_resume_path(canonical_resume_path, rank)
        rank_resume_files.append(rank_resume_path.name)
        shard_state = _refresh_resume_time_stats(_load_resume_state(rank_resume_path))
        shard_volume_shape = _volume_end_from_state(shard_state.get("volume_shape"))
        if tuple(shard_volume_shape) != tuple(volume_shape):
            raise ValueError(
                f"Rank {rank} resume volume shape mismatch: resume={shard_volume_shape}, current={volume_shape}"
            )
        shard_saving = _as_zyx_tuple(
            shard_state.get("saving_size"), f"saving_size in {rank_resume_path.name}"
        )
        if tuple(shard_saving) != tuple(saving_size):
            raise ValueError(
                f"Rank {rank} resume saving_size mismatch: resume={shard_saving}, current={saving_size}"
            )
        _merge_chunk_stats(merged_stats, shard_state.get("stats", {}))
        _merge_chunk_records(merged_chunks, shard_state.get("chunks", {}))
        if shard_state.get("shard_complete", False):
            completed_ranks.append(rank)

    if len(completed_ranks) != int(ctx["world_size"]):
        raise RuntimeError(
            f"Cannot finalize distributed resume: only completed ranks {completed_ranks} out of {ctx['world_size']}."
        )

    global_state = _build_resume_state(
        volume_shape,
        saving_size,
        model_name,
        hm_threshold,
        [int(volume_shape[0]), 0, 0],
        resume_kind="global",
        distributed_metadata={
            "world_size": int(ctx["world_size"]),
            "rank_resume_files": rank_resume_files,
            "completed_ranks": completed_ranks,
        },
        stats=merged_stats,
        chunks=merged_chunks,
    )
    _save_resume_state(canonical_resume_path, global_state)
    return global_state


def _finalize_dynamic_resume(
    canonical_resume_path,
    ctx,
    volume_shape,
    saving_size,
    model_name,
    hm_threshold,
    positions,
    work_dir,
):
    merged_stats = {}
    merged_chunks = {}
    missing = []
    for position in positions:
        marker = _load_dynamic_done_marker(work_dir, position)
        if marker is None:
            missing.append(_chunk_key_from_position(position))
            continue
        marker_record = marker.get("record")
        if marker_record is not None:
            _record_chunk_record(merged_chunks, position, marker_record)
        if not marker.get("skipped", False):
            num_pos = marker.get("num_pos")
            if num_pos is None:
                raise ValueError(
                    f"Dynamic scheduler marker for {_chunk_key_from_position(position)} is missing num_pos."
                )
            _record_chunk_stats(merged_stats, position, int(num_pos))

    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f", ... ({len(missing)} missing total)"
        raise RuntimeError(
            f"Cannot finalize dynamic inference; missing done markers: {preview}{suffix}"
        )

    completed_ranks = []
    rank_resume_files = []
    for rank in range(int(ctx["world_size"])):
        rank_resume_path = _rank_resume_path(canonical_resume_path, rank)
        rank_resume_files.append(rank_resume_path.name)
        if rank_resume_path.exists():
            try:
                shard_state = _load_resume_state(rank_resume_path)
            except Exception:
                continue
            if shard_state.get("shard_complete", False):
                completed_ranks.append(rank)

    if len(completed_ranks) != int(ctx["world_size"]):
        raise RuntimeError(
            f"Cannot finalize dynamic inference: only completed ranks {completed_ranks} "
            f"out of {ctx['world_size']}."
        )

    global_state = _build_resume_state(
        volume_shape,
        saving_size,
        model_name,
        hm_threshold,
        [int(volume_shape[0]), 0, 0],
        resume_kind="global",
        distributed_metadata={
            "world_size": int(ctx["world_size"]),
            "rank_resume_files": rank_resume_files,
            "completed_ranks": completed_ranks,
            "schedule_mode": "dynamic",
            "dynamic_work_dir": Path(work_dir).name,
        },
        stats=merged_stats,
        chunks=merged_chunks,
    )
    _save_resume_state(canonical_resume_path, global_state)
    return global_state


def _pending_rank_shards(canonical_resume_path, ctx):
    pending = []
    for rank in range(int(ctx["world_size"])):
        rank_resume_path = _rank_resume_path(canonical_resume_path, rank)
        if not rank_resume_path.exists():
            pending.append(f"rank{rank}:missing")
            continue
        try:
            shard_state = _load_resume_state(rank_resume_path)
        except Exception:
            pending.append(f"rank{rank}:unreadable")
            continue
        if not shard_state.get("shard_complete", False):
            pending.append(f"rank{rank}:running")
    return pending


def _wait_for_rank_shards(
    canonical_resume_path, ctx, *, poll_seconds=15.0, log_every_seconds=120.0
):
    prefix = _rank_prefix(ctx)
    last_log_time = 0.0
    while True:
        pending = _pending_rank_shards(canonical_resume_path, ctx)
        if not pending:
            return
        now = time.time()
        if now - last_log_time >= log_every_seconds:
            print(f"{prefix}Waiting for rank shards to finish before merge: {', '.join(pending)}")
            last_log_time = now
        time.sleep(poll_seconds)


def run_unlabeled_whole_brain_pipeline(args, ctx):
    if not args.data_path:
        raise ValueError("--data_path is required for infer mode.")
    if not args.model_arch:
        raise ValueError("--model_arch is required for infer mode.")
    if not args.model:
        raise ValueError("--model is required for infer mode.")

    device = ctx["device"]
    prefix = _rank_prefix(ctx)
    input_size = _as_zyx_tuple(args.input_size, "input_size")
    overlap = _as_zyx_tuple(args.overlap, "overlap")
    saving_size = _as_zyx_tuple(args.saving_size, "saving_size")
    hm_threshold = float(args.hm_threshold)
    min_intensity = float(args.min_intensity)
    requested_batch_size = max(1, int(args.batch_size))
    batch_size = _effective_batch_size(args, prefix)
    prefetch_workers = max(1, int(args.prefetch_workers))
    io_workers = max(1, int(args.io_workers))
    schedule_mode = str(getattr(args, "schedule_mode", "static"))
    if not ctx["distributed"]:
        schedule_mode = "static"

    if any(v <= 0 for v in input_size):
        raise ValueError(f"input_size must be positive in all axes, got {input_size}")
    if any(v <= 0 for v in saving_size):
        raise ValueError(f"saving_size must be positive in all axes, got {saving_size}")
    if any(v < 0 for v in overlap):
        raise ValueError(f"overlap must be non-negative, got {overlap}")

    inner_stride = tuple(input_size[i] - 2 * overlap[i] for i in range(3))
    if any(v <= 0 for v in inner_stride):
        raise ValueError(
            f"Invalid overlap={overlap} for input_size={input_size}. "
            f"Require input_size - 2*overlap > 0 for each axis."
        )

    model_name, model = _load_single_hm_model(args, device)

    volume = _open_volume_reader(args.data_path)
    volume_shape = _get_volume_shape_zyx(volume)
    print(f"{prefix}Loaded volume from {args.data_path} with shape zyx={volume_shape}.")

    out_dir = Path(args.out_dir)

    # --- Safety check: detect already-completed inference ---
    completed_json, completed_state = _find_completed_resume_json(out_dir, volume_shape)
    if completed_json is not None:
        if ctx["distributed"] and ctx["rank"] != 0:
            return
        print(f"{prefix}Inference already complete for this volume (found {completed_json}).")
        print(f"{prefix}Proceeding to z-stack conversion instead of re-processing.")
        zstack_dir = Path(args.zstack_out_dir) if args.zstack_out_dir else out_dir / "zstack"
        if _is_zstack_complete(zstack_dir, volume_shape[0]):
            print(f"{prefix}Z-stack already complete at {zstack_dir}. Nothing to do.")
            return
        args.zstack_resume_json = str(completed_json)
        run_zstack_assembly(args)
        return

    heatmap_dir = out_dir / "heatmap"
    pred_mip_dir = out_dir / "pred_mip"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    pred_mip_dir.mkdir(parents=True, exist_ok=True)

    done_position = [int(volume_shape[0]), 0, 0]

    if args.resume_from:
        requested_resume_path = out_dir / Path(args.resume_from)
        canonical_resume_path = (
            _canonical_resume_path(requested_resume_path)
            if ctx["distributed"]
            else requested_resume_path
        )
        rank_resume_path = (
            _rank_resume_path(requested_resume_path, ctx["rank"])
            if ctx["distributed"]
            else requested_resume_path
        )
        if ctx["distributed"]:
            if not canonical_resume_path.exists() and not rank_resume_path.exists():
                raise FileNotFoundError(
                    f"Resume json not found: expected {canonical_resume_path} or {rank_resume_path}"
                )
            if not rank_resume_path.exists() and canonical_resume_path.exists():
                canonical_state = _load_resume_state(canonical_resume_path)
                if (
                    canonical_state.get("resume_kind") != "rank_shard"
                    and list(canonical_state.get("current_position", [])) != done_position
                ):
                    raise ValueError(
                        "Cannot resume an incomplete single-process/global log with torchrun. "
                        "Resume from the rank shard logs or restart without --resume_from."
                    )
        else:
            if not rank_resume_path.exists():
                raise FileNotFoundError(f"Resume json not found: {rank_resume_path}")
    else:
        timestamp = time.strftime("%Y%m%d%H%M", time.localtime())
        if ctx["distributed"]:
            run_tokens = [timestamp if ctx["rank"] == 0 else None]
            dist.broadcast_object_list(run_tokens, src=0)
            timestamp = run_tokens[0]
            canonical_resume_path = out_dir / f"log_{timestamp}.json"
            rank_resume_path = _rank_resume_path(canonical_resume_path, ctx["rank"])
        else:
            rank_resume_path = out_dir / f"log_{timestamp}.json"
            canonical_resume_path = rank_resume_path

    if rank_resume_path.exists():
        state = _refresh_resume_time_stats(_load_resume_state(rank_resume_path))
        state_volume_shape = _volume_end_from_state(state.get("volume_shape"))
        if tuple(state_volume_shape) != tuple(volume_shape):
            raise ValueError(
                f"Resume volume shape mismatch: resume={state_volume_shape}, current={volume_shape}"
            )
        resume_saving = _as_zyx_tuple(state.get("saving_size"), "saving_size in resume json")
        if resume_saving != saving_size:
            print(
                f"{prefix}Using saving_size from resume json: {resume_saving} (args was {saving_size})."
            )
            saving_size = resume_saving
        resume_hm_thr = float(state.get("hm_threshold", hm_threshold))
        if abs(resume_hm_thr - hm_threshold) > 1e-8:
            print(
                f"{prefix}Using hm_threshold from resume json: {resume_hm_thr} (args was {hm_threshold})."
            )
            hm_threshold = resume_hm_thr
        state.setdefault("stats", {})
        state.setdefault("chunks", {})
        saved_dist_meta = dict(state.get("distributed", {})) if ctx["distributed"] else {}
    else:
        state = None
        saved_dist_meta = {}

    positions = _build_chunk_positions(volume_shape, saving_size)
    dynamic_work_dir = None
    if ctx["distributed"] and schedule_mode == "dynamic":
        dynamic_work_dir = _dynamic_work_dir(canonical_resume_path)
        if ctx["rank"] == 0:
            _prepare_dynamic_work_dir(dynamic_work_dir, positions, prefix=prefix)
        dist.barrier()
        shard_positions = positions
    else:
        shard_positions = (
            positions[ctx["rank"] :: ctx["world_size"]] if ctx["distributed"] else positions
        )

    if ctx["distributed"] and ctx["rank"] == 0 and not canonical_resume_path.exists():
        global_start_position = positions[0] if positions else tuple(done_position)
        global_state = _build_resume_state(
            volume_shape,
            saving_size,
            model_name,
            hm_threshold,
            global_start_position,
            resume_kind="global",
            distributed_metadata={
                "world_size": int(ctx["world_size"]),
                "rank_resume_files": [
                    _rank_resume_path(canonical_resume_path, rank).name
                    for rank in range(int(ctx["world_size"]))
                ],
                "completed_ranks": [],
                "schedule_mode": schedule_mode,
                "dynamic_work_dir": Path(dynamic_work_dir).name
                if dynamic_work_dir is not None
                else None,
            },
        )
        _save_resume_state(canonical_resume_path, global_state)
    if ctx["distributed"]:
        dist.barrier()

    if state is not None:
        state.setdefault("current_position", list(shard_positions[0]) if shard_positions else [])
        if ctx["distributed"]:
            state["resume_kind"] = "rank_shard"
            saved_world_size = int(saved_dist_meta.get("world_size", ctx["world_size"]))
            if schedule_mode != "dynamic" and saved_world_size != int(ctx["world_size"]):
                raise ValueError(
                    f"Rank resume world_size mismatch: resume={saved_world_size}, current={ctx['world_size']}"
                )
            state["distributed"] = _build_dist_metadata(
                ctx,
                canonical_resume=canonical_resume_path.name,
                schedule_mode=schedule_mode,
                dynamic_work_dir=Path(dynamic_work_dir).name
                if dynamic_work_dir is not None
                else None,
            )
            if schedule_mode == "dynamic":
                state["shard_complete"] = False
            else:
                state.setdefault("shard_complete", False)
    else:
        initial_position = shard_positions[0] if shard_positions else ()
        state = _build_resume_state(
            volume_shape,
            saving_size,
            model_name,
            hm_threshold,
            initial_position,
            resume_kind="rank_shard" if ctx["distributed"] else "global",
            distributed_metadata=_build_dist_metadata(
                ctx,
                canonical_resume=canonical_resume_path.name,
                schedule_mode=schedule_mode,
                dynamic_work_dir=Path(dynamic_work_dir).name
                if dynamic_work_dir is not None
                else None,
            )
            if ctx["distributed"]
            else None,
            shard_complete=(len(shard_positions) == 0 and schedule_mode != "dynamic"),
        )
        _save_resume_state(rank_resume_path, state)

    if ctx["distributed"] and schedule_mode == "dynamic":
        current_position = ()
        start_idx = 0
    elif ctx["distributed"]:
        if state.get("shard_complete", False):
            current_position = ()
            start_idx = len(shard_positions)
        else:
            current_position = tuple(int(v) for v in state.get("current_position", []))
            if not shard_positions:
                current_position = ()
                start_idx = 0
            else:
                if not current_position:
                    current_position = tuple(int(v) for v in shard_positions[0])
                if current_position not in shard_positions:
                    raise ValueError(
                        f"Invalid current_position={current_position} for rank {ctx['rank']} shard."
                    )
                start_idx = shard_positions.index(current_position)
    else:
        current_position = tuple(int(v) for v in state.get("current_position", [0, 0, 0]))
        if list(current_position) == done_position:
            print(f"{prefix}Resume state indicates processing is already complete.")
            return
        if current_position not in positions:
            raise ValueError(
                f"Invalid current_position={current_position} for volume_shape={volume_shape} "
                f"and saving_size={saving_size}."
            )
        start_idx = positions.index(current_position)

    assigned_positions = len(shard_positions)
    print(
        f"{prefix}Running model `{model_name}` with input_size={input_size}, overlap={overlap}, "
        f"inner_stride={inner_stride}, saving_size={saving_size}, batch_size={batch_size} "
        f"(requested={requested_batch_size}), "
        f"prefetch_workers={prefetch_workers}, io_workers={io_workers}, schedule_mode={schedule_mode}, "
        f"assigned_chunks={assigned_positions}, start_position={current_position if current_position else 'done'}."
    )

    if ctx["distributed"] and schedule_mode == "dynamic":
        position_to_index = {
            tuple(int(v) for v in position): idx for idx, position in enumerate(positions)
        }
        while True:
            claimed_position = _claim_next_dynamic_position(dynamic_work_dir, positions, ctx)
            if claimed_position is None:
                break

            chunk_start_time = time.time()
            idx = position_to_index[claimed_position]
            z0, y0, x0 = claimed_position
            z1 = min(z0 + saving_size[0], volume_shape[0])
            y1 = min(y0 + saving_size[1], volume_shape[1])
            x1 = min(x0 + saving_size[2], volume_shape[2])

            state["current_position"] = [int(z0), int(y0), int(x0)]
            _save_resume_state(rank_resume_path, state)

            completed_count = _count_dynamic_done(dynamic_work_dir)
            valid_chunk = _to_3d_numpy(volume[z0:z1, y0:y1, x0:x1], dtype=np.float32)
            chunk_max = float(valid_chunk.max()) if valid_chunk.size > 0 else 0.0
            del valid_chunk
            print(
                f"{prefix}[dynamic {completed_count + 1}/{len(positions)}; chunk {idx + 1}] "
                f"claimed zyx=({z0},{y0},{x0}) valid_shape=({z1-z0},{y1-y0},{x1-x0}) "
                f"max={chunk_max:.4f}"
            )

            if chunk_max <= min_intensity:
                print(
                    f"{prefix}skip chunk: max {chunk_max:.4f} <= min_intensity {min_intensity:.4f}. "
                    f"Not writing heatmap/stat entry."
                )
                processing_time_seconds = time.time() - chunk_start_time
                record = _make_chunk_record(
                    (z0, y0, x0),
                    (z1, y1, x1),
                    num_pos=0,
                    skipped=True,
                    processing_time_seconds=processing_time_seconds,
                    rank=ctx["rank"],
                    device=device,
                )
                _record_chunk_record(state["chunks"], (z0, y0, x0), record)
                _refresh_resume_time_stats(state)
                state["current_position"] = []
                _save_resume_state(rank_resume_path, state)
                _mark_dynamic_position_done(
                    dynamic_work_dir,
                    claimed_position,
                    ctx,
                    skipped=True,
                    num_pos=None,
                    record=record,
                )
                continue

            specs = _collect_patch_specs(
                z0, y0, x0, z1, y1, x1, volume_shape, inner_stride, overlap
            )

            hm_results = []
            with torch.no_grad():
                for batch_specs, batch_np in _prefetch_patches(
                    volume,
                    volume_shape,
                    specs,
                    input_size,
                    args.local_normalize,
                    batch_size,
                    prefetch_workers,
                ):
                    batch_t = torch.from_numpy(batch_np).to(device, non_blocking=True)
                    ds_idx = torch.zeros(batch_t.shape[0], device=device)
                    outputs = model(batch_t, ds_idx)

                    pred_hm_batch = outputs["pred_hm"]
                    for i in range(pred_hm_batch.shape[0]):
                        single_out = {"pred_hm": pred_hm_batch[i : i + 1]}
                        hm_patch = _extract_pred_hm_np(single_out)
                        hm_patch = _resize_hm_patch_to_input(hm_patch, input_size)
                        hm_results.append(hm_patch)

            pred_hm_chunk = _scatter_hm_to_chunk(
                hm_results,
                specs,
                z0,
                y0,
                x0,
                z1,
                y1,
                x1,
                overlap,
                inner_stride,
                input_size,
                saving_size,
            )
            num_pos = int(np.count_nonzero(pred_hm_chunk > hm_threshold))

            compute_time_seconds = time.time() - chunk_start_time
            hm_path, mip_head, mip_tail, written_num_pos, write_time_seconds = _write_chunk_work(
                heatmap_dir,
                pred_mip_dir,
                z0,
                y0,
                x0,
                pred_hm_chunk,
                volume,
                volume_shape,
                saving_size,
                hm_threshold,
            )
            processing_time_seconds = time.time() - chunk_start_time
            record = _make_chunk_record(
                (z0, y0, x0),
                (z1, y1, x1),
                num_pos=written_num_pos,
                skipped=False,
                heatmap_path=hm_path,
                mip_head_path=mip_head,
                mip_tail_path=mip_tail,
                processing_time_seconds=processing_time_seconds,
                compute_time_seconds=compute_time_seconds,
                write_time_seconds=write_time_seconds,
                rank=ctx["rank"],
                device=device,
            )
            _record_chunk_stats(state["stats"], (z0, y0, x0), written_num_pos)
            _record_chunk_record(state["chunks"], (z0, y0, x0), record)
            _refresh_resume_time_stats(state)
            state["current_position"] = []
            _save_resume_state(rank_resume_path, state)
            _mark_dynamic_position_done(
                dynamic_work_dir,
                claimed_position,
                ctx,
                skipped=False,
                num_pos=written_num_pos,
                record=record,
            )
            print(
                f"{prefix}saved {hm_path} + {mip_head} + {mip_tail} "
                f"| positives(>{hm_threshold})={written_num_pos} "
                f"| time={processing_time_seconds:.1f}s"
            )
            if written_num_pos != num_pos:
                print(
                    f"{prefix}Warning: written positive count {written_num_pos} differs from "
                    f"in-memory count {num_pos}."
                )

        state["current_position"] = []
        state["shard_complete"] = True
        _save_resume_state(rank_resume_path, state)
        if ctx["rank"] == 0:
            _wait_for_rank_shards(canonical_resume_path, ctx)
            _finalize_dynamic_resume(
                canonical_resume_path,
                ctx,
                volume_shape,
                saving_size,
                model_name,
                hm_threshold,
                positions,
                dynamic_work_dir,
            )
            print(
                f"{prefix}Finished dynamic whole-brain inference. Global resume saved to {canonical_resume_path}."
            )
        else:
            print(f"{prefix}Dynamic rank shard complete. Resume saved to {rank_resume_path}.")
        return

    write_executor = ThreadPoolExecutor(max_workers=io_workers)
    pending_write_future = None
    pending_write_meta = None

    for idx in range(start_idx, len(shard_positions)):
        chunk_start_time = time.time()
        z0, y0, x0 = shard_positions[idx]
        z1 = min(z0 + saving_size[0], volume_shape[0])
        y1 = min(y0 + saving_size[1], volume_shape[1])
        x1 = min(x0 + saving_size[2], volume_shape[2])

        valid_chunk = _to_3d_numpy(volume[z0:z1, y0:y1, x0:x1], dtype=np.float32)
        chunk_max = float(valid_chunk.max()) if valid_chunk.size > 0 else 0.0
        del valid_chunk
        print(
            f"{prefix}[{idx + 1}/{len(shard_positions)}] chunk zyx=({z0},{y0},{x0}) "
            f"valid_shape=({z1-z0},{y1-y0},{x1-x0}) "
            f"max={chunk_max:.4f}"
        )

        if (idx + 1) < len(shard_positions):
            next_position = shard_positions[idx + 1]
        else:
            next_position = None if ctx["distributed"] else tuple(done_position)
        if chunk_max <= min_intensity:
            print(
                f"{prefix}skip chunk: max {chunk_max:.4f} <= min_intensity {min_intensity:.4f}. "
                f"Not writing heatmap/stat entry."
            )
            processing_time_seconds = time.time() - chunk_start_time
            record = _make_chunk_record(
                (z0, y0, x0),
                (z1, y1, x1),
                num_pos=0,
                skipped=True,
                processing_time_seconds=processing_time_seconds,
                rank=ctx["rank"],
                device=device,
            )
            _record_chunk_record(state["chunks"], (z0, y0, x0), record)
            _refresh_resume_time_stats(state)
            if ctx["distributed"]:
                state["current_position"] = [int(v) for v in next_position] if next_position else []
                state["shard_complete"] = next_position is None
            else:
                state["current_position"] = [
                    int(next_position[0]),
                    int(next_position[1]),
                    int(next_position[2]),
                ]
            _save_resume_state(rank_resume_path, state)
            continue

        # Collect all patch positions for this chunk
        specs = _collect_patch_specs(z0, y0, x0, z1, y1, x1, volume_shape, inner_stride, overlap)

        # Batched inference with prefetching
        hm_results = []
        with torch.no_grad():
            for batch_specs, batch_np in _prefetch_patches(
                volume,
                volume_shape,
                specs,
                input_size,
                args.local_normalize,
                batch_size,
                prefetch_workers,
            ):
                batch_t = torch.from_numpy(batch_np).to(device, non_blocking=True)
                ds_idx = torch.zeros(batch_t.shape[0], device=device)
                outputs = model(batch_t, ds_idx)

                # Extract per-sample heatmaps
                pred_hm_batch = outputs["pred_hm"]
                for i in range(pred_hm_batch.shape[0]):
                    single_out = {"pred_hm": pred_hm_batch[i : i + 1]}
                    hm_patch = _extract_pred_hm_np(single_out)
                    hm_patch = _resize_hm_patch_to_input(hm_patch, input_size)
                    hm_results.append(hm_patch)

        # Scatter all heatmaps into chunk buffer
        pred_hm_chunk = _scatter_hm_to_chunk(
            hm_results,
            specs,
            z0,
            y0,
            x0,
            z1,
            y1,
            x1,
            overlap,
            inner_stride,
            input_size,
            saving_size,
        )
        compute_time_seconds = time.time() - chunk_start_time

        # Wait for previous async write to complete
        if pending_write_future is not None:
            (
                prev_hm_path,
                prev_mip_head,
                prev_mip_tail,
                prev_num_pos,
                prev_write_seconds,
            ) = pending_write_future.result()
            prev_processing_seconds = float(pending_write_meta["compute_time_seconds"]) + float(
                prev_write_seconds
            )
            prev_record = _make_chunk_record(
                pending_write_meta["start"],
                pending_write_meta["end"],
                num_pos=prev_num_pos,
                skipped=False,
                heatmap_path=prev_hm_path,
                mip_head_path=prev_mip_head,
                mip_tail_path=prev_mip_tail,
                processing_time_seconds=prev_processing_seconds,
                compute_time_seconds=pending_write_meta["compute_time_seconds"],
                write_time_seconds=prev_write_seconds,
                rank=pending_write_meta["rank"],
                device=pending_write_meta["device"],
            )
            _record_chunk_record(state["chunks"], pending_write_meta["start"], prev_record)
            _refresh_resume_time_stats(state)
            _save_resume_state(rank_resume_path, state)
            print(
                f"{prefix}saved {prev_hm_path} + {prev_mip_head} + {prev_mip_tail} "
                f"| positives(>{hm_threshold})={prev_num_pos} "
                f"| time={prev_processing_seconds:.1f}s"
            )
            pending_write_future = None
            pending_write_meta = None

        # Record stats and update resume state
        num_pos = int(np.count_nonzero(pred_hm_chunk > hm_threshold))
        _record_chunk_stats(state["stats"], (z0, y0, x0), num_pos)
        if ctx["distributed"]:
            state["current_position"] = [int(v) for v in next_position] if next_position else []
            state["shard_complete"] = next_position is None
        else:
            state["current_position"] = [
                int(next_position[0]),
                int(next_position[1]),
                int(next_position[2]),
            ]
        _save_resume_state(rank_resume_path, state)

        # Submit chunk write asynchronously (copy data since buffer will be overwritten)
        pending_write_future = write_executor.submit(
            _write_chunk_work,
            heatmap_dir,
            pred_mip_dir,
            z0,
            y0,
            x0,
            pred_hm_chunk.copy(),
            volume,
            volume_shape,
            saving_size,
            hm_threshold,
        )
        pending_write_meta = {
            "start": (z0, y0, x0),
            "end": (z1, y1, x1),
            "compute_time_seconds": compute_time_seconds,
            "rank": ctx["rank"],
            "device": device,
        }

    # Wait for the last write
    if pending_write_future is not None:
        (
            prev_hm_path,
            prev_mip_head,
            prev_mip_tail,
            prev_num_pos,
            prev_write_seconds,
        ) = pending_write_future.result()
        prev_processing_seconds = float(pending_write_meta["compute_time_seconds"]) + float(
            prev_write_seconds
        )
        prev_record = _make_chunk_record(
            pending_write_meta["start"],
            pending_write_meta["end"],
            num_pos=prev_num_pos,
            skipped=False,
            heatmap_path=prev_hm_path,
            mip_head_path=prev_mip_head,
            mip_tail_path=prev_mip_tail,
            processing_time_seconds=prev_processing_seconds,
            compute_time_seconds=pending_write_meta["compute_time_seconds"],
            write_time_seconds=prev_write_seconds,
            rank=pending_write_meta["rank"],
            device=pending_write_meta["device"],
        )
        _record_chunk_record(state["chunks"], pending_write_meta["start"], prev_record)
        _refresh_resume_time_stats(state)
        _save_resume_state(rank_resume_path, state)
        print(
            f"{prefix}saved {prev_hm_path} + {prev_mip_head} + {prev_mip_tail} "
            f"| positives(>{hm_threshold})={prev_num_pos} "
            f"| time={prev_processing_seconds:.1f}s"
        )

    write_executor.shutdown(wait=True)
    if ctx["distributed"]:
        state["current_position"] = []
        state["shard_complete"] = True
        _save_resume_state(rank_resume_path, state)
        if ctx["rank"] == 0:
            _wait_for_rank_shards(canonical_resume_path, ctx)
            global_state = _finalize_sharded_resume(
                canonical_resume_path, ctx, volume_shape, saving_size, model_name, hm_threshold,
            )
            print(
                f"{prefix}Finished sharded whole-brain inference. Global resume saved to {canonical_resume_path}."
            )
        else:
            print(f"{prefix}Rank shard complete. Resume saved to {rank_resume_path}.")
    else:
        state["current_position"] = [
            int(done_position[0]),
            int(done_position[1]),
            int(done_position[2]),
        ]
        _save_resume_state(rank_resume_path, state)
        print(f"{prefix}Finished whole-brain inference. Resume state saved to {rank_resume_path}.")


def main(args):
    mode = getattr(args, "mode", "infer")
    if mode == "zstack":
        run_zstack_assembly(args)
    elif mode == "zstack-review":
        run_zstack_review(args)
    elif mode == "ims":
        run_ims_export(args)
    elif mode == "pretif2zstack":
        run_pretif_to_zstack(args)
    elif mode == "heatmap_counts":
        run_heatmap_tile_counts(args)
    elif mode == "heatmap_density":
        run_heatmap_perpixel_density(args)
    elif mode == "merge_channels":
        run_merge_channels(args)
    else:
        ctx = _init_dist_context(args)
        try:
            run_unlabeled_whole_brain_pipeline(args, ctx)
        finally:
            _destroy_dist_context(ctx)


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    main(args)
