# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-30

Initial release.

### Added

- `AUSTLayer` and `aust.kan` for building group-shared KANs in JAX and Flax NNX.
  Choose no translation, a first-order approximation, an exact translation, or
  an independently weighted derivative term.
- PAU (versions A–D), Fourier, Chebyshev, Legendre, Hermite, Taylor and cubic
  B-spline bases. Fourier, Hermite and Taylor support factored exact translations.
- Variance-preserving weight initialization and Sprecher translation initialization
  with a configurable share of output variance.
- MLP, MLP-PAU, GR-PAU and per-edge FourierKAN blocks for comparison experiments.
- `aust.inspect` helpers to read translations and remove translations or derivative
  terms in place for ablation studies.
- Optional fused CUDA kernels for PAU version A, Fourier, Hermite and Taylor,
  with forward and backward passes. JAX/XLA remains the default on CPU and GPU.
- A [training example](https://github.com/newbee1905/aust/blob/v0.1.0/examples/train.py) and
  [GPU benchmarks](https://github.com/newbee1905/aust/blob/v0.1.0/benchmarks/README.md).

### Compatibility

- Requires Python 3.12 or newer. Tested on Python 3.12–3.14.
- Pins JAX to `0.11.2` because Flax NNX `0.12.12` fails to import with JAX `0.12.2`.

[Unreleased]: https://github.com/newbee1905/aust/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/newbee1905/aust/releases/tag/v0.1.0
