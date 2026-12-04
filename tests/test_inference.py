"""Synthetic CPU checks for restored whole-brain neurite inference."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import h5py
import numpy as np
import tifffile
import torch

from inference import inference_axonseg_hmonly_whole_brain as inference


class ConstantHeatmapModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images, dataset_idx):
        self.calls += 1
        assert tuple(dataset_idx.shape) == (images.shape[0],)
        return {
            "pred_hm": torch.full(
                (images.shape[0], 1) + tuple(size // 2 for size in images.shape[2:]),
                0.75,
                device=images.device,
            )
        }


class InferenceTests(unittest.TestCase):
    def test_model_loading_uses_retained_architecture_with_hmonly_label(self):
        args = inference.get_args_parser().parse_args(
            ["--model_arch", "mae_vit_base_patch16_1c_32", "--model", "hmonly_preview"]
        )
        model = MagicMock()
        with patch.object(
            inference.models_mae_axon_hm, args.model_arch, return_value=model
        ), patch.object(inference.torch, "load", return_value={"model": {}}) as load:
            name, result = inference._load_single_hm_model(args, torch.device("cpu"))
        self.assertEqual(name, args.model)
        self.assertIs(result, model)
        load.assert_called_once_with(args.checkpoint, map_location="cpu")
        model.load_state_dict.assert_called_once_with({}, strict=True)
        model.eval.assert_called_once_with()

    def test_tiled_tiff_inference_resume_zstack_and_ims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "input.tif"
            volume = np.ones((3, 3, 5), dtype=np.uint16)
            tifffile.imwrite(str(image), volume, photometric="minisblack")
            args = inference.get_args_parser().parse_args(
                [
                    "--device",
                    "cpu",
                    "--data_path",
                    str(image),
                    "--model_arch",
                    "mae_vit_base_patch16_1c_32",
                    "--model",
                    "synthetic",
                    "--input_size",
                    "4",
                    "8",
                    "8",
                    "--overlap",
                    "1",
                    "2",
                    "2",
                    "--saving_size",
                    "4",
                    "4",
                    "4",
                    "--batch_size",
                    "2",
                    "--out_dir",
                    str(root / "output"),
                ]
            )
            model = ConstantHeatmapModel()
            ctx = {
                "device": torch.device("cpu"),
                "distributed": False,
                "rank": 0,
                "local_rank": 0,
                "world_size": 1,
            }
            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                inference, "_load_single_hm_model", return_value=(args.model, model)
            ):
                inference.run_unlabeled_whole_brain_pipeline(args, ctx)
                output = Path(args.out_dir)
                chunks = inference._discover_chunks(output / "heatmap")
                self.assertEqual(set(chunks), {(0, 0, 0), (0, 0, 4)})
                log = next(output.glob("log_*.json"))
                state = json.loads(log.read_text())
                self.assertEqual(state["current_position"], [3, 0, 0])
                self.assertEqual(sum(c["num_pos"] for c in state["chunks"].values()), volume.size)
                self.assertEqual(len(list((output / "pred_mip").glob("*.png"))), 4)

                # Simulate an interrupted run whose final chunk needs redoing.
                final_position = (0, 0, 4)
                chunks[final_position].unlink()
                state["current_position"] = list(final_position)
                state["chunks"].pop(inference._chunk_key_from_position(final_position))
                inference._save_resume_state(log, state)
                args.resume_from = log.name
                previous_calls = model.calls
                inference.run_unlabeled_whole_brain_pipeline(args, ctx)
                self.assertEqual(model.calls, previous_calls + 1)
                self.assertTrue(chunks[final_position].is_file())
                self.assertEqual(json.loads(log.read_text())["current_position"], [3, 0, 0])

                inference.run_zstack_assembly(args)
                stack = np.stack(
                    [
                        tifffile.imread(str(inference._zstack_slice_path(output / "zstack", z)))
                        for z in range(volume.shape[0])
                    ]
                )
                self.assertEqual(stack.shape, volume.shape)
                np.testing.assert_allclose(stack, np.float32(191 / 255.0))

                inference.run_ims_export(args)
                with h5py.File(str(output / "prediction.ims"), "r") as handle:
                    exported = handle["DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data"][:]
                self.assertEqual(exported.shape, volume.shape)
                np.testing.assert_array_equal(exported, np.full(volume.shape, 74, dtype=np.uint16))

    def test_dynamic_scheduler_excludes_claimed_and_completed_chunks(self):
        with tempfile.TemporaryDirectory() as directory:
            positions = [(0, 0, 0), (0, 0, 4)]
            rank0 = {"rank": 0, "local_rank": 0, "device": torch.device("cpu")}
            rank1 = dict(rank0, rank=1, local_rank=1)
            inference._prepare_dynamic_work_dir(directory, positions)
            self.assertEqual(
                inference._claim_next_dynamic_position(directory, positions, rank0), positions[0]
            )
            self.assertEqual(
                inference._claim_next_dynamic_position(directory, positions, rank1), positions[1]
            )
            self.assertIsNone(inference._claim_next_dynamic_position(directory, positions, rank0))
            inference._mark_dynamic_position_done(
                directory, positions[0], rank0, skipped=False, num_pos=8
            )
            # An unfinished claim becomes available after restarting, while a completed chunk stays done.
            inference._prepare_dynamic_work_dir(directory, positions)
            self.assertEqual(
                inference._claim_next_dynamic_position(directory, positions, rank0), positions[1]
            )
            self.assertEqual(inference._count_dynamic_done(directory), 1)


if __name__ == "__main__":
    unittest.main()
