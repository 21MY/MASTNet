"""Exercise real training/resume/evaluation/prediction CLIs on synthetic private fixtures.

Run from the repository root: python tools/smoke.py --work /temporary/path
The --work directory must not exist. No manuscript dataset or pretrained weights are used.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               YOLO_CONFIG_DIR=str(work / "ultralytics"), MPLBACKEND="Agg")
    records = []

    def run(*arguments):
        command = [sys.executable, *map(str, arguments)]
        with (work / "commands.log").open("a", encoding="utf-8") as log:
            log.write("\nCOMMAND " + repr(command) + "\n")
            log.flush()
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Failed: {arguments}. See {work / 'commands.log'}")
        records.append({"command": [str(v) for v in arguments], "exit_code": result.returncode})
        print("passed:", *arguments[:3], flush=True)

    def dump(name, value):
        path = work / name
        path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        return path

    rng = np.random.default_rng(7)
    for i in range(2):
        Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(work / f"frame{i}.png")
    (work / "sources.csv").write_text("source_id,image,site,split\na,frame0.png,plot1,train\nb,frame1.png,plot1,val\n")
    profiles = {str(s): [{"parameters": dict(scale=s, sigma_x=0, sigma_y=0, theta=0, sigma_base=0)}] for s in (2, 3, 4)}
    (work / "profile.json").write_text(json.dumps({"profiles": profiles}))
    run("-m", "gcid.prepare", "--sources", work / "sources.csv", "--profile", work / "profile.json",
        "--output", work / "pairs", "--height", 24, "--width", 32)
    srmodel = dump("srmodel.yaml", {"generator": {"args": dict(channels=8, num_blocks=2, condition_dim=8, scales=[2, 3, 4])},
        "discriminator": {"args": {"channels": 8}}, "gan_loss": {"lambda_res": 1., "lambda_adv": .01}})
    srdata = dump("srdata.yaml", {"train": "pairs/train.jsonl", "val": "pairs/val.jsonl", "test": "pairs/val.jsonl", "crop_border": 0})
    config = {"model": str(srmodel), "data": str(srdata), "output": "sr_run", "epochs": 1,
        "batch_size": 2, "workers": 0, "learning_rate": .0001, "betas": [.9, .99], "seed": 42, "device": "cpu"}
    srcfg = dump("srtrain.yaml", config)
    run("-m", "acsrnet.train", "--config", srcfg)
    config["epochs"] = 2
    dump("srtrain.yaml", config)
    run("-m", "acsrnet.train", "--config", srcfg, "--resume", work / "sr_run/latest.pt")
    config["output"] = "sr_continuous"
    dump("srcontinuous.yaml", config)
    run("-m", "acsrnet.train", "--config", work / "srcontinuous.yaml")
    resumed = torch.load(work / "sr_run/latest.pt", map_location="cpu", weights_only=True)
    continuous = torch.load(work / "sr_continuous/latest.pt", map_location="cpu", weights_only=True)
    for name in ("generator", "discriminator"):
        for key, value in resumed[name].items():
            torch.testing.assert_close(value, continuous[name][key], atol=0, rtol=0)
    records.append({"check": "SR resumed/continuous generator+discriminator states are bit-identical", "passed": True})
    for split in ("val", "test"):
        run("-m", "acsrnet.evaluate", "--data", srdata, "--weights", work / "sr_run/best.pt",
            "--split", split, "--output", work / f"sr_{split}.json")
    for scale in (2, 3, 4):
        low = work / f"pairs/LR/000001_0000_s{scale}.png"
        run("-m", "acsrnet.predict", "--weights", work / "sr_run/best.pt", "--input", low,
            "--output", work / f"sr_x{scale}.png", "--relative-gsd", scale, "--scale", scale,
            "--output-size", 24, 32)
        assert Image.open(work / f"sr_x{scale}.png").size == (32, 24)

    detroot = work / "detection"
    for split in ("train", "val", "test"):
        for directory in ("images", "labels"):
            (detroot / directory / split).mkdir(parents=True)
        for i in range(2):
            Image.fromarray(rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)).save(detroot / "images" / split / f"{i}.png")
            (detroot / "labels" / split / f"{i}.txt").write_text("0 0.5 0.5 0.25 0.25\n")
    detdata = dump("detdata.yaml", {"path": str(detroot), "train": "images/train", "val": "images/val",
        "test": "images/test", "names": {0: "TLB"}, "input_hw": [64, 96], "split_index": "index.csv"})
    with (detroot / "index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["source_id", "site", "split", "image"])
        for split in ("train", "val", "test"):
            for i in range(2):
                writer.writerow([f"{split}_{i}", "heldout" if split == "test" else "development",
                                 split, f"images/{split}/{i}.png"])
    detcfg = dump("dettrain.yaml", {"model": str(ROOT / "configs/models/MASTNet.yaml"), "data": str(detdata),
        "epochs": 1, "imgsz": 96, "batch": 2, "workers": 0, "device": "cpu", "pretrained": False,
        "amp": False, "optimizer": "AdamW", "lr0": .001, "seed": 42, "project": str(work / "det_run"),
        "name": "train", "plots": False, "val": True, "mosaic": 0., "multi_scale": False})
    run("-m", "mastnet.train", "--config", detcfg)
    detweights = work / "det_run/train/weights/best.pt"
    # Interrupt immediately after saving an optimizer-containing epoch-one
    # checkpoint, then exercise the public resume CLI for epoch two.
    resume_cfg = yaml.safe_load(detcfg.read_text())
    resume_cfg.update(epochs=2, project=str(work / "det_resume"))
    resume_config = dump("detresume.yaml", resume_cfg)
    kwargs = {k: v for k, v in resume_cfg.items() if k != "model"}
    program = ("from mastnet.model import MASTNet\n"
        f"m=MASTNet({str(ROOT / 'configs/models/MASTNet.yaml')!r},task='detect')\n"
        "def stop(trainer):\n"
        "    if trainer.epoch == 0: raise RuntimeError('intentional smoke interruption')\n"
        "m.add_callback('on_model_save',stop)\n"
        "try:\n"
        f"    m.train(**{kwargs!r})\n"
        "except RuntimeError as exc:\n"
        "    if str(exc) != 'intentional smoke interruption': raise\n")
    run("-c", program)
    interrupted = work / "det_resume/train/weights/last.pt"
    interrupted_state = torch.load(interrupted, map_location="cpu", weights_only=False)
    assert interrupted_state["epoch"] == 0 and interrupted_state["optimizer"] is not None
    run("-m", "mastnet.train", "--config", resume_config, "--resume", interrupted)
    with (work / "det_resume/train/results.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 2
    records.append({"check": "Detector epoch-one interrupted checkpoint resumes through epoch two", "passed": True})
    for split in ("val", "test"):
        run("-m", "mastnet." + split, "--weights", detweights, "--data", detdata, "--imgsz", 96,
            "--project", work / "det_metrics")
    run("-m", "mastnet.predict", "--weights", detweights, "--source", detroot / "images/test/0.png", "--imgsz", 96)
    run("-m", "mastnet.pipeline", "--sr-weights", work / "sr_run/best.pt", "--det-weights", detweights,
        "--source", work / "pairs/LR/000001_0000_s3.png", "--output", work / "pipeline", "--scale", 3,
        "--relative-gsd", 3, "--output-size", 24, 32)
    (work / "verification.json").write_text(json.dumps({"dataset": "deterministic synthetic fixtures; not paper accuracy",
        "commands": records}, indent=2), encoding="utf-8")
    print("All integration checks passed.")


if __name__ == "__main__":
    main()
