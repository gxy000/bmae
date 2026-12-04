"""Exercise experiment staging/cleanup with temporary files and fake GPU commands."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
SAMPLE = "20260923_16_45_40_xg_08_left_001_Destripe_DONE"
CHANNELS = {"488": "Ex_488_Em_488F", "561": "Ex_561_Em_561F", "640": "Ex_640_Em_640F"}

FAKE_TOOL = r"""
import glob
import json
import os
from pathlib import Path
import subprocess
import sys

name = Path(sys.argv[0]).name
args = sys.argv[1:]
root = Path(os.environ["EXPERIMENT_TEST_ROOT"])
with (root / "calls.jsonl").open("a") as f:
    f.write(json.dumps({"command": name, "args": args}) + "\n")

def value(flag):
    return args[args.index(flag) + 1]

if name == "stat":
    print(1 if os.environ.get("SAME_DEVICE") == "1" or Path(args[-1]) == root / "ssd1" else 2)
elif name == "rsync":
    destination = Path(args[-1])
    prediction_archive = destination.name == "prediction_by_25xmodel" and root / "archive" in destination.parents
    if prediction_archive and os.environ.get("FAIL_ARCHIVE") == "1":
        sys.exit(23)
    if prediction_archive and "-rln" in args and os.environ.get("FAIL_VERIFY") == "1":
        print("missing_or_different_size.tif")
    else:
        sys.exit(subprocess.call(["/usr/bin/rsync"] + args))
elif name == "precomputed-tif":
    assert glob.glob(value("--source")), "No source TIFFs matched"
    destination = Path(value("--dest"))
    assert root in destination.parents
    level = destination / "1_1_1"
    level.mkdir(parents=True, exist_ok=True)
    (destination / "info").write_text('{"type": "image"}')
    (level / "precomputed.blockfs").write_text(json.dumps({"data": str(level / "blocks")}))
    (level / "blocks").write_text("synthetic block data")
elif name == "blockfs-rebase":
    index = Path(args[0]).resolve()
    assert root in index.parents
    if os.environ.get("FAIL_REBASE") == "1":
        sys.exit(13)
    index.write_text(json.dumps({"data": str(index.parent / "blocks")}))
elif name in ("python", "torchrun"):
    destination = Path(value("--out_dir"))
    assert root in destination.parents
    mode = value("--mode") if "--mode" in args else "infer"
    if mode == "infer":
        assert (Path(value("--data_path")) / "info").is_file()
        (destination / "heatmap").mkdir(parents=True, exist_ok=True)
        (destination / "pred_mip").mkdir(exist_ok=True)
        (destination / "heatmap/z0_y0_x0.tif").write_text("synthetic heatmap")
        (destination / "pred_mip/z0_y0_x0.png").write_text("synthetic preview")
        (destination / "log_202612040001.json").write_text('{"current_position": [1, 0, 0]}')
        (destination / "log_202612040001.rank000.json").write_text('{}')
    elif mode == "zstack":
        assert (Path(value("--heatmap_dir")) / "heatmap/z0_y0_x0.tif").is_file()
        slices = destination / "zstack_u16"
        slices.mkdir(parents=True, exist_ok=True)
        (slices / "im_Z_00000.tiff").write_text("synthetic prediction slice")
    elif mode == "zstack-review":
        assert (destination / "zstack_u16/im_Z_00000.tiff").is_file()
    else:
        raise AssertionError(mode)
else:
    raise AssertionError(name)
"""


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="bmae-experiment-test-")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ("bin", "ssd1", "ssd2", "dataset"):
            (self.root / name).mkdir()
        for channel in CHANNELS.values():
            source = self.root / "dataset" / (channel + "_stitched")
            source.mkdir()
            (source / "702130_430610_000000.tif").write_text("original TIFF data")
        self.checkpoint = self.root / "checkpoint.pth"
        self.checkpoint.write_text("synthetic weights")
        tool = self.root / "bin/fake_tool"
        tool.write_text("#!" + sys.executable + "\n" + FAKE_TOOL)
        tool.chmod(0o755)
        for name in ("stat", "rsync", "precomputed-tif", "blockfs-rebase", "python", "torchrun"):
            (self.root / "bin" / name).symlink_to(tool.name)

    def paths(self, wave):
        relative = Path(SAMPLE) / "test-run" / CHANNELS[wave]
        return (
            self.root / "archive" / relative,
            self.root / "ssd1/mae_brain/experiments" / relative,
            self.root / "ssd2/mae_brain/experiments" / relative,
        )

    def run_script(self, wave, stage="all", **overrides):
        env = dict(
            os.environ,
            PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"],
            EXPERIMENT_TEST_ROOT=str(self.root),
            DATASET_ROOT=str(self.root / "dataset"),
            TIFF_SOURCE=str(self.root / "dataset" / (CHANNELS[wave] + "_stitched")),
            RAW_PRECOMPUTED_SOURCE=str(self.root / "dataset" / (CHANNELS[wave] + "_precomputed")),
            SSD1_ROOT=str(self.root / "ssd1"),
            SSD2_ROOT=str(self.root / "ssd2"),
            FS_ROOT=str(self.root / "archive"),
            RUN_NAME="test-run",
            CHECKPOINT=str(self.checkpoint),
            NPROC_PER_NODE="2",
        )
        env.update(overrides)
        return subprocess.run(
            [
                "bash",
                str(REPO / "draft/experiments" / ("neuriteseg_xg08_left_" + wave + ".sh")),
                stage,
            ],
            cwd="/tmp",
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )

    def calls(self):
        return [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]

    def assert_finished(self, wave):
        archive, ssd1, ssd2 = self.paths(wave)
        for marker in (".raw_ready", ".infer_done", ".zstack_done", ".precompute_done"):
            self.assertTrue((archive / marker).is_file(), marker)
        prediction = archive / "prediction_by_25xmodel"
        for name in (
            "heatmap/z0_y0_x0.tif",
            "log_202612040001.json",
            "zstack_u16/im_Z_00000.tiff",
            "zstack_u16_pretif/info",
        ):
            self.assertTrue((prediction / name).is_file(), name)
        for path in (
            ssd1 / "raw_tiffs",
            ssd1 / "prediction_by_25xmodel",
            ssd1 / "zstack_u16_pretif",
            ssd2 / "raw_precomputed",
            ssd2 / "prediction_by_25xmodel/zstack_u16",
        ):
            self.assertFalse(path.exists(), str(path))
        self.assertTrue(
            (
                self.root / "dataset" / (CHANNELS[wave] + "_stitched") / "702130_430610_000000.tif"
            ).is_file()
        )

    def test_full_staging_archive_cleanup_and_completed_rerun(self):
        result = self.run_script("488")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_finished("488")
        archive, _, _ = self.paths("488")
        self.assertTrue((archive / "raw_precomputed/info").is_file())
        from inference.inference_axonseg_hmonly_whole_brain import get_args_parser

        for call in self.calls():
            if call["command"] in ("python", "torchrun"):
                argv = call["args"]
                parsed = get_args_parser().parse_args(argv[argv.index("-m") + 2 :])
                if parsed.mode == "infer":
                    self.assertEqual(parsed.input_size, [32, 256, 256])
                    self.assertEqual(parsed.hm_threshold, 0.15)
                    self.assertEqual(parsed.min_intensity, 300)
        previous = len(self.calls())
        result = self.run_script("488")
        self.assertEqual(result.returncode, 0, result.stderr)
        # Only the two filesystem checks run again; computation and transfers stay complete.
        self.assertEqual(len(self.calls()) - previous, 2)
        # Restarting a later stage also finishes cleanup interrupted after an earlier archive.
        _, ssd1, ssd2 = self.paths("488")
        (ssd2 / "raw_precomputed").mkdir()
        (ssd2 / "raw_precomputed/info").write_text("leftover intermediate")
        result = self.run_script("488", stage="zstack")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((ssd2 / "raw_precomputed").exists())
        (ssd1 / "prediction_by_25xmodel").mkdir()
        result = self.run_script("488", stage="precompute")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((ssd1 / "prediction_by_25xmodel").exists())

    def test_existing_precomputed_skips_raw_conversion_and_preserves_source(self):
        source = self.root / "dataset" / (CHANNELS["561"] + "_precomputed")
        level = source / "1_1_1"
        level.mkdir(parents=True)
        (source / "info").write_text('{"type": "image"}')
        index = level / "precomputed.blockfs"
        index.write_text('{"data": "original filesystem index"}')
        (level / "blocks").write_text("original filesystem data")
        digest = hashlib.sha256(index.read_bytes()).hexdigest()
        result = self.run_script("561", NPROC_PER_NODE="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_finished("561")
        self.assertEqual(hashlib.sha256(index.read_bytes()).hexdigest(), digest)
        conversions = [c for c in self.calls() if c["command"] == "precomputed-tif"]
        self.assertEqual(len(conversions), 1)
        self.assertIn("im_Z_*.tiff", conversions[0]["args"][1])
        inference_calls = [
            c
            for c in self.calls()
            if c["command"] in ("python", "torchrun") and "--mode" not in c["args"]
        ]
        self.assertEqual(inference_calls[0]["command"], "python")

    def test_failed_archive_preserves_both_local_intermediates_and_can_retry(self):
        result = self.run_script("640", FAIL_ARCHIVE="1")
        self.assertNotEqual(result.returncode, 0)
        archive, ssd1, ssd2 = self.paths("640")
        self.assertFalse((archive / ".infer_done").exists())
        self.assertTrue((ssd1 / "prediction_by_25xmodel/heatmap/z0_y0_x0.tif").is_file())
        self.assertTrue((ssd2 / "raw_precomputed/info").is_file())
        result = self.run_script("640", FAIL_ARCHIVE="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_finished("640")
        inference_calls = [
            c
            for c in self.calls()
            if c["command"] in ("python", "torchrun") and "--mode" not in c["args"]
        ]
        self.assertEqual(len(inference_calls), 1)

    def test_failed_archive_verification_prevents_cleanup(self):
        result = self.run_script("488", FAIL_VERIFY="1")
        self.assertNotEqual(result.returncode, 0)
        archive, ssd1, ssd2 = self.paths("488")
        self.assertIn("Archive verification failed", result.stderr)
        self.assertFalse((archive / ".infer_done").exists())
        self.assertTrue((ssd1 / "prediction_by_25xmodel/heatmap/z0_y0_x0.tif").is_file())
        self.assertTrue((ssd2 / "raw_precomputed/info").is_file())

    def test_two_aliases_of_one_filesystem_are_rejected(self):
        result = self.run_script("488", SAME_DEVICE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("two different SSD filesystems", result.stderr)
        self.assertFalse((self.root / "archive").exists())

    def test_failed_rebase_does_not_mark_raw_prepared_or_delete_local_inputs(self):
        result = self.run_script("488", FAIL_REBASE="1")
        self.assertNotEqual(result.returncode, 0)
        archive, ssd1, ssd2 = self.paths("488")
        self.assertIn("BlockFS rebase failed", result.stderr)
        self.assertFalse((archive / ".raw_ready").exists())
        self.assertTrue((ssd1 / "raw_tiffs/702130_430610_000000.tif").is_file())
        self.assertTrue((ssd2 / "raw_precomputed/info").is_file())


if __name__ == "__main__":
    unittest.main()
