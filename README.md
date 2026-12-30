# Bean Leaf Classification — CNN Resolution vs. Latency Benchmark

Experimental comparison of test accuracy, Macro-F1, and single-image CPU inference latency for TensorFlow/Keras CNNs trained at **160×160** vs. **96×96** input resolution on the three-class Bean Leaf dataset (*Angular Leaf Spot*, *Bean Rust*, *Healthy*).

> Built as part of a collaborative deep learning experiment; this repository contains the CNN training, evaluation, and CPU latency benchmarking code and outputs that I implemented and ran.

![Bean Leaf Input Resolution Comparison](assets/bean_leaf_input_sizes.png)

## Benchmark Setup

- **Dataset:** Official Bean Leaf splits (`128` test images across 3 classes; downloaded with checksum verification inside the notebook — raw images are omitted to keep the repo lightweight).
- **Stack:** Python, TensorFlow 2.21 / Keras, pandas, NumPy.
- **Latency protocol:** 6 randomised passes × 128 test images (`768` timed calls per model, batch size `1`, after 20 warm-up calls on CPU with `tf.function`).

## Test Results

| Input Resolution | Correct / Test Images | Test Accuracy | Macro-F1 | Median CPU Latency (ms) | IQR (Q1–Q3, ms) |
|---|---:|---:|---:|---:|---:|
| **160 × 160** | **94 / 128** | **73.44%** | **0.7301** | 6.85 ms | 6.66 – 7.83 ms |
| **96 × 96** | **91 / 128** | **71.09%** | **0.7077** | **3.40 ms** | **3.28 – 3.86 ms** |

Moving from `96×96` to `160×160` gained `+2.34` percentage points in test accuracy (`+3` test images, Macro-F1 `+0.0224`) at ~`2.0×` median single-image CPU latency.

## Files

- [`notebooks/bean_leaf_cnn_classification.ipynb`](notebooks/bean_leaf_cnn_classification.ipynb) — End-to-end experiment notebook (data loading, CNN training, test evaluation, error analysis, latency benchmarking)
- [`results/test_metrics.csv`](results/test_metrics.csv) — Held-out test accuracy and Macro-F1
- [`results/timing_summary.csv`](results/timing_summary.csv) & [`results/timing_settings.json`](results/timing_settings.json) — Single-image CPU latency summary and runtime configuration
- [`assets/bean_leaf_input_sizes.png`](assets/bean_leaf_input_sizes.png) — Input resolution visual comparison
