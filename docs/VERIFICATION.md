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
python tools/benchmark.py --device cuda --height 600 --width 800 --warmup 50 --iterations 200 --output runs/benchmark.json
```

The benchmark times 200 detector forward passes after 50 warm-up passes using one FP32 RGB image per batch. Use `--device cpu` for CPU timing.

The script initializes the detector from its YAML configuration and times the forward pass on a synthetic input. It estimates GFLOPs as twice the MAC count reported by THOP divided by 10⁹. Model size is the serialized FP32 state dictionary in MiB (2²⁰ bytes).
