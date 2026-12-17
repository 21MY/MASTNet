"""Measure the released detector; separate parameter count, storage, FLOPs and latency."""
import argparse
import io
import json
from pathlib import Path
import platform
import time
import torch
from mastnet.model import MASTDetectionModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("configs/models/MASTNet.yaml"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--height", type=int, default=600)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--iterations", type=int, default=30)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.iterations < 1 or a.warmup < 0:
        p.error("iterations must be positive; warmup must be nonnegative")
    torch.set_num_threads(a.threads)
    model = MASTDetectionModel(a.model).to(a.device).eval()
    image = torch.rand(1, 3, a.height, a.width, device=a.device)
    parameter_count = sum(v.numel() for v in model.parameters())
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    def synchronize():
        if str(a.device).startswith("cuda"):
            torch.cuda.synchronize()
    with torch.inference_mode():
        for _ in range(a.warmup):
            model(image)
        synchronize()
        start = time.perf_counter()
        for _ in range(a.iterations):
            model(image)
        synchronize()
        latency = (time.perf_counter() - start) / a.iterations
    # THOP counts supported Conv/Linear/normalization ops. Wavelet, gates,
    # interpolation, softmax and tensor operations are not a full FLOP count.
    from thop import profile
    with torch.inference_mode():
        macs, _ = profile(model, inputs=(image,), verbose=False)
    report = {"source": "measured on released code; random weights; no NMS/preprocessing/SR",
        "input_bchw": list(image.shape), "dtype": "float32", "batch": 1,
        "parameters": parameter_count, "parameter_fp32_MB_decimal": parameter_count * 4 / 1e6,
        "state_dict_serialized_MB_decimal": buffer.tell() / 1e6,
        "supported_ops_2xMAC_GFLOPs": 2 * macs / 1e9,
        "latency_ms": latency * 1000, "fps": 1 / latency,
        "iterations": a.iterations, "warmup": a.warmup, "threads": a.threads,
        "torch": torch.__version__, "device": a.device,
        "hardware": torch.cuda.get_device_name() if str(a.device).startswith("cuda") else platform.processor()}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
