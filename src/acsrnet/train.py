"""Train multi-scale ACSRNet, validate each epoch, and resume optimizer/RNG states."""
import argparse
import json
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from .model import ACSRGenerator, UNetDiscriminator, train_step
from .data import PairedDataset, ScaleBatches, assert_disjoint
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = args.config.resolve().parent
    architecture = yaml.safe_load((base / cfg["model"]).read_text(encoding="utf-8"))
    data_path = base / cfg["data"]
    data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = cfg["device"]
    train = PairedDataset(data_path.parent / data["train"], fourfold_flips=cfg.get("fourfold_flips", False))
    val = PairedDataset(data_path.parent / data["val"])
    assert_disjoint(train, val)
    sampler = ScaleBatches(train.keys, cfg["batch_size"], cfg["seed"])
    train_loader = DataLoader(train, batch_sampler=sampler, num_workers=cfg["workers"])
    val_loader = DataLoader(val, batch_size=1)
    g = ACSRGenerator(**architecture["generator"]["args"]).to(device)
    d = UNetDiscriminator(**architecture["discriminator"]["args"]).to(device)
    og = torch.optim.Adam(g.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]))
    od = torch.optim.Adam(d.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]))
    start, best = 0, -float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if ckpt["generator_config"] != g.config or ckpt["discriminator_config"] != d.config:
            raise ValueError("Resume architecture differs from checkpoint.")
        g.load_state_dict(ckpt["generator"])
        d.load_state_dict(ckpt["discriminator"])
        og.load_state_dict(ckpt["optimizer_g"])
        od.load_state_dict(ckpt["optimizer_d"])
        start, best = ckpt["epoch"], ckpt["best_psnr"]
        torch.set_rng_state(ckpt["torch_rng"])
        if str(device).startswith("cuda") and ckpt["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
    output = base / cfg["output"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump({"train": cfg, "model": architecture, "data": data}), encoding="utf-8")
    for epoch in range(start, cfg["epochs"]):
        sampler.epoch = epoch
        sums, count = {}, 0
        for batch in train_loader:
            scales = batch["scale"]
            if not (scales == scales[0]).all():
                raise ValueError("A mini-batch contains multiple reconstruction scales.")
            valid = tuple(int(v) for v in batch["valid_hw"][0])
            lr, hr, gsd = [batch[key].to(device) for key in ("lr", "hr", "gsd")]
            losses = train_step(g, d, lr, hr, gsd, og, od,
                                **architecture["gan_loss"], scale=int(scales[0]), valid_hw=valid,
                                valid_yx=batch["valid_yx"].tolist())
            count += lr.shape[0]
            for key, value in losses.items():
                sums[key] = sums.get(key, 0) + value * lr.shape[0]
        metrics = evaluate(g, val_loader, device, data["crop_border"])
        improved = metrics["macro_psnr_rgb"] > best
        best = max(best, metrics["macro_psnr_rgb"])
        record = {"epoch": epoch + 1, **{k: v / count for k, v in sums.items()}, **metrics}
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        checkpoint = {"epoch": epoch + 1, "best_psnr": best,
            "generator": g.state_dict(), "discriminator": d.state_dict(),
            "generator_config": g.config, "discriminator_config": d.config,
            "optimizer_g": og.state_dict(), "optimizer_d": od.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else None}
        torch.save(checkpoint, output / "latest.pt")
        if improved:
            torch.save(checkpoint, output / "best.pt")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
