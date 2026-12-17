# Tests and benchmarks

## Tests

Run the unit tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

The integration test uses synthetic images to run data preparation, training, checkpoint recovery, evaluation and inference. Choose a new directory for each run.

```bash
python tools/smoke.py --work runs/smoke
```

## MASTNet inference speed

```bash
python tools/benchmark.py --device cuda --height 600 --width 800 --output runs/benchmark.json
```

The benchmark measures the detector forward pass on a single 600 × 800 RGB image in FP32. It averages 30 runs after 10 warm-up passes. Use `--device cpu` for a CPU benchmark.

| GPU | Parameters | GFLOPs | Latency | Throughput |
|---|---:|---:|---:|---:|
| NVIDIA GeForce RTX 4070 Laptop GPU | 4.03M | 16.58 | 29.20 ms | 34.25 FPS |

[Benchmark results](benchmark_measured.json) · [Evaluation commands](EXPERIMENTS.md#evaluation)
