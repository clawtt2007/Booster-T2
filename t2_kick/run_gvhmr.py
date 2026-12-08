"""Run upstream GVHMR with the checkpoints referenced by its Colab demo."""

import argparse
import filecmp
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import sys

import torch


GVHMR_ROOT = Path(__file__).resolve().parents[1] / "GVHMR"
CHECKPOINTS = GVHMR_ROOT / "inputs/checkpoints"
PUBLISHED_SHA256 = {
    "gvhmr/gvhmr_siga24_release.ckpt": "4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91",
    "hmr2/epoch=10-step=25000.ckpt": "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e",
    "vitpose/vitpose-h-multi-coco.pth": "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc",
    "yolo/yolov8x.pt": "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b",
}


@lru_cache
def verify_checkpoint(path, expected_hash):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"GVHMR checkpoint hash mismatch: {path}")


@torch.no_grad()
def predict_on_cpu(cache_dir):
    from hydra.utils import instantiate
    from hmr4d.utils.geo.hmr_cam import normalize_kp2d
    from tools.demo.demo import load_data_dict, parse_args_to_cfg

    cfg = parse_args_to_cfg()
    if not cfg.static_cam:
        raise ValueError("CPU prediction from cache requires --static_cam.")
    cached_video = cache_dir / "0_input_video.mp4"
    if not cached_video.is_file() or not filecmp.cmp(cached_video, cfg.video_path, shallow=False):
        raise ValueError(f"Preprocessing cache is for a different video: {cache_dir}")

    print(f"Running GVHMR prediction on CPU with preprocessing from {cache_dir}", flush=True)
    for name in ("bbx", "vitpose", "vit_features"):
        destination = Path(cfg.paths[name])
        shutil.copyfile(cache_dir / "preprocess" / destination.name, destination)

    data = load_data_dict(cfg)
    model = instantiate(cfg.model, _recursive_=False).eval()
    model.load_pretrained_model(cfg.ckpt_path)
    # DemoPL.predict hardcodes CUDA for this batch. Call the same pipeline on CPU.
    batch = {name: data[name][None] for name in ("length", "bbx_xys", "K_fullimg", "cam_angvel", "f_imgseq")}
    batch["obs"] = normalize_kp2d(data["kp2d"], data["bbx_xys"])[None]
    outputs = model.pipeline(batch, train=False, postproc=True, static_cam=cfg.static_cam)
    prediction = {
        "smpl_params_global": {name: value[0] for name, value in outputs["pred_smpl_params_global"].items()},
        "smpl_params_incam": {name: value[0] for name, value in outputs["pred_smpl_params_incam"].items()},
        "K_fullimg": data["K_fullimg"],
        "net_outputs": outputs,
    }
    torch.save(prediction, cfg.paths.hmr4d_results)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--track-only", action="store_true")
    mode.add_argument("--cpu-from-cache", type=Path)
    args, demo_args = parser.parse_known_args()
    sys.argv[1:] = demo_args
    cache_dir = args.cpu_from_cache.expanduser().resolve() if args.cpu_from_cache else None
    original_load = torch.load

    def load_checkpoint(source, *args, **kwargs):
        if isinstance(source, (str, os.PathLike)):
            path = Path(source).resolve()
            if path.is_relative_to(CHECKPOINTS):
                expected_hash = PUBLISHED_SHA256.get(path.relative_to(CHECKPOINTS).as_posix())
                if expected_hash is not None:
                    verify_checkpoint(path, expected_hash)
                    # YOLOv8 and some training checkpoints serialize Python
                    # classes. Keep this compatibility option scoped to the
                    # known checkpoint files and preserve the default elsewhere.
                    kwargs.setdefault("weights_only", False)
        return original_load(source, *args, **kwargs)

    sys.path.insert(0, str(GVHMR_ROOT))
    os.chdir(GVHMR_ROOT)
    torch.load = load_checkpoint
    try:
        if cache_dir is not None:
            predict_on_cpu(cache_dir)
        elif args.track_only:
            from tools.demo.demo import Tracker, get_bbx_xys_from_xyxy, parse_args_to_cfg

            cfg = parse_args_to_cfg()
            output = Path(cfg.paths.bbx)
            if not output.exists():
                with torch.inference_mode():
                    boxes = Tracker().get_one_track(cfg.video_path).float()
                    cropped = get_bbx_xys_from_xyxy(boxes, base_enlarge=1.2).float()
                if not torch.isfinite(boxes).all():
                    raise RuntimeError("The person tracker returned non-finite boxes.")
                torch.save({"bbx_xyxy": boxes, "bbx_xys": cropped}, output)
            print(f"Person tracking ready at {output}")
        else:
            runpy.run_path(str(GVHMR_ROOT / "tools/demo/demo.py"), run_name="__main__")
    finally:
        torch.load = original_load


if __name__ == "__main__":
    main()
