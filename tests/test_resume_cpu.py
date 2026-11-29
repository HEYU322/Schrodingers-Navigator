"""Small CPU-only regression tests for canonical episode resume.

Run from repository root:
    python -m unittest discover -s tests -p 'test_resume_cpu.py'
"""
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import launch_parallel_eval as launcher
from runtime.episode_io import ResumeError, completed_episodes

RUN_ID = "a" * 32
ATTEMPT_ID = "b" * 32


class ResumeCpuTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        (self.directory / "run_info.json").write_text("{}", encoding="utf-8")
        self.manifest = {
            "split": "val", "seed": 0,
            "episodes": [
                {"global_index": i, "scene_id": "scene.glb", "episode_id": str(i)}
                for i in range(2)
            ],
        }
        self.settings = {"mode": "independent", "manifest": self.manifest}
        self.info = {
            "run_id": RUN_ID,
            "settings": self.settings,
            "attempts": [{
                "attempt_id": ATTEMPT_ID,
                "mode": "independent",
                "workers": [{"worker_id": 0}],
                "wall_seconds": 1.0,
            }],
        }

    def args(self, *, resume=True):
        return SimpleNamespace(
            mode="independent", groups=1, gpus=None, nav_workers=1,
            glee_gpus=None, flashworld_gpus=None, nav_gpus=None,
            glee_replicas=None, flashworld_replicas=None,
            worker_timeout=7200, output_dir=self.directory,
            episode_manifest=self.directory / "manifest.json",
            resume=resume, preflight=False, visualization="off", log_level="quiet",
            progress_every=25, min_free_memory_mib=0, max_gpu_utilization=100,
        )

    def mock_launch(self, stack):
        stack.enter_context(patch.dict(os.environ, {
            "NAV_MODEL_BACKEND": "local",
            "NAV_REQUEST_LOCAL_RNG": "1",
            "NAV_GLOBAL_EVAL_SEED": "0",
        }, clear=True))
        stack.enter_context(patch.object(launcher, "load_manifest", return_value=self.manifest))
        stack.enter_context(patch.object(launcher, "run_settings", return_value=self.settings))
        stack.enter_context(patch("runtime.eval_runtime.output_lock", return_value=nullcontext()))
        stack.enter_context(patch("runtime.scheduler.worker_fence", return_value=nullcontext()))
        read = stack.enter_context(patch("runtime.episode_io.read_run_info", return_value=self.info))
        scan = stack.enter_context(patch("runtime.episode_io.completed_episodes"))
        devices = stack.enter_context(patch.object(launcher, "select_evaluation_devices",
                                                  return_value=[{"index": 0}]))
        preflight = stack.enter_context(patch("runtime.eval_runtime.preflight"))
        capacity = stack.enter_context(patch("runtime.scheduler.validate_capacity"))
        coordinate = stack.enter_context(patch("runtime.scheduler.coordinate", return_value=0))
        ensure = stack.enter_context(patch.object(launcher, "ensure_run_info", return_value=self.info))
        return read, scan, devices, preflight, capacity, coordinate, ensure

    def test_completed_resume_does_not_touch_gpu_or_start_attempt(self):
        with ExitStack() as stack:
            read, scan, devices, preflight, capacity, coordinate, ensure = self.mock_launch(stack)
            scan.return_value = {0: object(), 1: object()}
            self.assertEqual(launcher.launch(self.args()), 0)
            read.assert_called_once()
            scan.assert_called_once()
            self.assertIs(scan.call_args.kwargs["info"], self.info)
            devices.assert_not_called()
            preflight.assert_not_called()
            capacity.assert_not_called()
            coordinate.assert_not_called()
            ensure.assert_not_called()

    def test_partial_resume_reuses_scan_for_scheduler(self):
        already_done = {0: object()}
        with ExitStack() as stack:
            read, scan, devices, preflight, capacity, coordinate, ensure = self.mock_launch(stack)
            scan.return_value = already_done
            self.assertEqual(launcher.launch(self.args()), 0)
            read.assert_called_once()
            scan.assert_called_once()
            devices.assert_called_once()
            preflight.assert_called_once()
            capacity.assert_called_once()
            coordinate.assert_called_once()
            self.assertIs(coordinate.call_args.kwargs["completed"], already_done)
            ensure.assert_not_called()

    def test_damaged_completion_record_is_not_skipped(self):
        with ExitStack() as stack:
            _, scan, devices, preflight, _, coordinate, _ = self.mock_launch(stack)
            scan.side_effect = ResumeError("Result identity/index differs from manifest.")
            with self.assertRaises(ResumeError):
                launcher.launch(self.args())
            devices.assert_not_called()
            preflight.assert_not_called()
            coordinate.assert_not_called()

    def test_incompatible_settings_are_rejected(self):
        with ExitStack() as stack:
            _, scan, devices, preflight, _, coordinate, _ = self.mock_launch(stack)
            stack.enter_context(patch.object(launcher, "run_settings", return_value={
                "mode": "independent", "manifest": {"episodes": []},
            }))
            with self.assertRaisesRegex(ValueError, "identical evaluation settings"):
                launcher.launch(self.args())
            scan.assert_not_called()
            devices.assert_not_called()
            preflight.assert_not_called()
            coordinate.assert_not_called()

    def test_new_run_starts_without_completion_scan(self):
        (self.directory / "run_info.json").unlink()
        with ExitStack() as stack:
            read, scan, devices, preflight, capacity, coordinate, ensure = self.mock_launch(stack)
            self.assertEqual(launcher.launch(self.args(resume=False)), 0)
            read.assert_not_called()
            scan.assert_not_called()
            devices.assert_called_once()
            preflight.assert_called_once()
            capacity.assert_called_once()
            ensure.assert_called_once()
            self.assertEqual(coordinate.call_args.kwargs["completed"], {})

    def test_actual_result_validation_with_supplied_metadata(self):
        episode_dir = self.directory / "episodes"
        episode_dir.mkdir()
        record = {
            "mode": "independent", "run_id": RUN_ID,
            "attempt_id": ATTEMPT_ID, "worker_id": 0,
            "termination": "TASK_STOP", "steps": 1,
            "metrics": {
                "episode_index": 0, "episode_id": "0", "scene_id": "scene.glb",
                "success": 1, "spl": 0.5, "distance_to_goal": 0.0,
                "object_goal": "bed",
            },
        }
        path = episode_dir / "000000.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        records = completed_episodes(self.directory, self.settings, RUN_ID, info=self.info)
        self.assertEqual(set(records), {0})
        record["metrics"]["episode_id"] = "wrong-episode"
        path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(ResumeError):
            completed_episodes(self.directory, self.settings, RUN_ID, info=self.info)


if __name__ == "__main__":
    unittest.main()
