# Benchmarks

Device: NVIDIA GeForce RTX 4090 Laptop GPU. Median of 100 steps after 10 warm-up steps; the training step is forward, backward and AdamW update. Scratch memory is XLA's `temp_size_in_bytes` for the compiled training step (activations and workspace beyond parameters and inputs). bfloat16 casts parameters and inputs; the CUDA kernels compute in float32 inside. Repeated runs vary by up to about 10%.

Reproduce: `XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=3 uv run python benchmarks/benchmark.py`

## feedforward: 2304 tokens, widths 128 → 512 → 128 (a small ViT feed-forward)

| method | backend | train ms f32 | train ms bf16 | forward ms f32 | forward ms bf16 | scratch MB f32 | scratch MB bf16 |
|---|---|---|---|---|---|---|---|
| MLP | xla | 0.56 | 0.67 | 0.26 | 0.25 | 12.1 | 9.0 |
| GR-KAN, PAU | cuda | 0.87 | 0.84 | 0.42 | 0.41 | 14.6 | 15.2 |
| GR-KAN, PAU | xla | 1.68 | 2.11 | 0.39 | 0.37 | 19.2 | 29.8 |
| PAUST | cuda | 1.15 | 1.01 | 0.50 | 0.47 | 30.4 | 25.9 |
| PAUST | xla | 2.24 | 3.21 | 0.49 | 0.44 | 56.3 | 57.4 |
| exact PAUST | xla | 17.56 | 14.51 | 2.09 | 2.34 | 1737.3 | 867.3 |
| GF-KAN | cuda | 0.77 | 0.84 | 0.35 | 0.39 | 14.6 | 15.2 |
| GF-KAN | xla | 0.98 | 1.60 | 0.37 | 0.35 | 66.4 | 61.9 |
| Fourier, linear shift | cuda | 0.95 | 1.12 | 0.43 | 0.44 | 30.4 | 25.9 |
| Fourier, linear shift | xla | 1.69 | 2.62 | 0.53 | 0.47 | 82.1 | 84.7 |
| FAUST | cuda | 1.97 | 1.93 | 0.62 | 0.65 | 80.9 | 82.5 |
| FAUST | xla | 3.20 | 3.89 | 0.99 | 0.95 | 166.2 | 160.0 |
| GR-KAN, Chebyshev | xla | 0.86 | 1.05 | 0.32 | 0.35 | 23.6 | 11.8 |
| PAUST, Chebyshev | xla | 1.51 | 1.56 | 0.40 | 0.45 | 66.4 | 66.4 |
| GR-KAN, Hermite | xla | 0.70 | 1.22 | 0.32 | 0.33 | 47.0 | 24.5 |
| exact Hermite | xla | 2.56 | 2.18 | 0.78 | 0.81 | 102.0 | 97.1 |

## probe: 256 rows, widths 1536 → 256 → 100 (a probe head)

| method | backend | train ms f32 | train ms bf16 | forward ms f32 | forward ms bf16 | scratch MB f32 | scratch MB bf16 |
|---|---|---|---|---|---|---|---|
| MLP | xla | 0.56 | 0.59 | 0.25 | 0.25 | 2.0 | 2.0 |
| GR-KAN, PAU | cuda | 0.79 | 0.95 | 0.37 | 0.41 | 2.0 | 4.5 |
| GR-KAN, PAU | xla | 0.79 | 2.97 | 0.36 | 0.42 | 2.3 | 2.1 |
| PAUST | cuda | 0.92 | 1.16 | 0.44 | 0.56 | 4.0 | 6.0 |
| PAUST | xla | 1.12 | 2.69 | 0.47 | 0.50 | 9.2 | 6.8 |
| exact PAUST | xla | 5.07 | 6.23 | 1.03 | 0.87 | 197.3 | 99.2 |
| GF-KAN | cuda | 0.79 | 0.82 | 0.41 | 0.38 | 2.0 | 4.5 |
| GF-KAN | xla | 0.78 | 2.93 | 0.40 | 0.42 | 17.0 | 17.6 |
| Fourier, linear shift | cuda | 1.06 | 1.12 | 0.43 | 0.54 | 4.0 | 6.0 |
| Fourier, linear shift | xla | 1.16 | 3.33 | 0.43 | 0.44 | 19.5 | 18.6 |
| FAUST | cuda | 1.51 | 1.20 | 0.51 | 0.54 | 49.5 | 45.6 |
| FAUST | xla | 1.75 | 3.90 | 0.62 | 0.55 | 64.8 | 57.1 |
| GR-KAN, Chebyshev | xla | 0.75 | 1.30 | 0.37 | 0.38 | 3.5 | 5.3 |
| PAUST, Chebyshev | xla | 0.86 | 2.08 | 0.38 | 0.46 | 10.5 | 9.6 |
| GR-KAN, Hermite | xla | 0.67 | 1.38 | 0.30 | 0.31 | 11.3 | 7.5 |
| exact Hermite | xla | 1.32 | 1.19 | 0.53 | 0.54 | 36.6 | 28.6 |
