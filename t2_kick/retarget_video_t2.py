#!/usr/bin/env python3
"""Recover motion from a fixed-camera video and retarget it to Booster T2."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


SCRIPT_DIR = Path(__file__).resolve().parent
GVHMR_DIR = SCRIPT_DIR.parent / "GVHMR"
BODY_MODELS = GVHMR_DIR / "inputs/checkpoints/body_models"


def require_30fps(video):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,avg_frame_rate", "-of", "json", str(video)],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    streams = json.loads(probe.stdout).get("streams", [])
    # The upstream demo writes its video at 30 FPS, and GMR reads predictions at 30 FPS.
    if not streams or any(streams[0].get(key) != "30/1" for key in ("r_frame_rate", "avg_frame_rate")):
        raise ValueError("Expected a 30 FPS video. Convert other inputs to constant 30 FPS with FFmpeg first.")


def run_stage(conda, env, script, *args):
    print(f"[{env}] Running {script}", flush=True)
    subprocess.run(
        [conda, "run", "--no-capture-output", "-n", env, "python", "-E", str(SCRIPT_DIR / script),
         *map(str, args)],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--video", type=Path, default=GVHMR_DIR / "video/kick_1_30fps.mp4",
                        help="Input video at 30 FPS (default: GVHMR/video/kick_1_30fps.mp4)")
    inputs.add_argument("--gvhmr-results", type=Path,
                        help="Retarget an existing hmr4d_results.pt directly")
    parser.add_argument("--f-mm", type=int, default=24, help="Full-frame equivalent focal length in mm (default: 24)")
    parser.add_argument("--cpu-from-cache", type=Path,
                        help="Run GVHMR prediction on CPU using a prior demo directory for the same video")
    parser.add_argument("--calibration-frame", type=int, default=70,
                        help="Zero-based standing frame for T2 calibration (default: 70)")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "retarget_outputs",
                        help="Parent directory for the new run folder (default: t2_kick/retarget_outputs)")
    args = parser.parse_args()
    if args.f_mm <= 0 or args.calibration_frame < 0:
        parser.error("The focal length must be positive and the calibration frame must be nonnegative.")
    if args.cpu_from_cache is not None and args.gvhmr_results is not None:
        parser.error("CPU prediction from cache requires a video input.")

    conda = (
        os.environ.get("CONDA_EXE")
        or shutil.which("conda")
        or shutil.which(str(Path.home() / "miniconda3/bin/conda"))
    )
    if not conda:
        parser.error("Conda executable not found. Add Conda to PATH or set CONDA_EXE.")

    source = (args.gvhmr_results or args.video).expanduser().resolve()
    if not source.is_file():
        parser.error(f"Input file not found: {source}")
    if args.gvhmr_results is None:
        require_30fps(source)

    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    # A fresh folder prevents GVHMR's cache from reusing predictions with different intrinsics.
    run_dir = Path(tempfile.mkdtemp(prefix="t2_", dir=output_root))
    print(f"Output directory: {run_dir}", flush=True)

    results = source
    if args.gvhmr_results is None:
        print(f"Fixed camera with {args.f_mm} mm full-frame equivalent focal length", flush=True)
        # Keep the upstream Hydra video_name override independent of the source filename.
        video = run_dir / "input.mp4"
        video.symlink_to(source)
        hmr_output = run_dir / "gvhmr"
        cpu_args = []
        if args.cpu_from_cache is not None:
            cpu_args = ["--cpu-from-cache", args.cpu_from_cache.expanduser().resolve()]
        run_stage(conda, "gvhmr", "run_gvhmr.py", "--video", video,
                  "--output_root", json.dumps(str(hmr_output), ensure_ascii=False),
                  "--static_cam", "--f_mm", args.f_mm, *cpu_args)
        results = hmr_output / video.stem / "hmr4d_results.pt"
        if not results.is_file() or results.stat().st_size == 0:
            raise RuntimeError(f"GVHMR did not produce a prediction: {results}")

    run_stage(conda, "gmr", "retarget_t2.py", "--gvhmr-results", results,
              "--body-models", BODY_MODELS, "--calibration-frame", args.calibration_frame,
              "--output", run_dir / "kick_t2.csv")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Retargeting failed: {error}") from None
