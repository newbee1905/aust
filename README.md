# aust

KAN layers with group-shared bases and Sprecher translations, in JAX / Flax NNX:

$$y_q = \sum_p W_{pq}\,F_{g(p)}(x_p + t_q)$$

| method | basis | `shift` |
|---|---|---|
| GR-KAN (KAT) | `PAU` | `"none"` |
| PAUST | `PAU` | `"linear"` (first order in t) |
| exact PAUST, grouped GS-KAN | any | `"exact"` (tiled over all edges) |
| GF-KAN | `Fourier` | `"none"` |
| FAUST | `Fourier` | `"exact"` (factored, rank 2K + 1) |
| exact Hermite / Taylor layer | `AppellPolynomial` | `"exact"` (factored, rank degree + 1) |
| F′ control | any | `"free"` (F W + F′ V) |
| GR-PAU, MLP-PAU | `PAU` | `aust.gr_pau`, `aust.mlp_pau` |

## Install

Use Python 3.12–3.14 in a fresh virtual environment. From the project root, choose one:

```sh
python -m pip install .                 # CPU
python -m pip install '.[gpu]'          # NVIDIA GPU, JAX CUDA 12
python -m pip install '.[cuda-kernel]'  # also install the compiler for fused kernels
```

For collaborators without a checkout, build with `uv build` and share the wheel from `dist/`.
Install the downloaded file with `python -m pip install ./aust-0.1.0-py3-none-any.whl`.
For GPU support, use `'./aust-0.1.0-py3-none-any.whl[gpu]'` instead.

## Quick start

```python
import jax.numpy as jnp
from flax import nnx

import aust

rngs = nnx.Rngs(0)

basis = aust.PAU.create("silu", num_groups=8, version="A", shared_coefficients="numerator", rngs=rngs)
layer = aust.AUSTLayer.create(128, 512, basis, shift="linear", translation_init="sprecher", rngs=rngs)

# KAT-style feed-forward block: identity start, then SiLU start
feedforward = aust.kan(
	[128, 512, 128],
	basis="fourier",
	basis_targets=("identity", "silu"),
	shift="exact",
	rngs=rngs,
)

x = jnp.ones((4, 128))
assert layer(x).shape == (4, 512)
assert feedforward(x).shape == (4, 128)

aust.inspect.translations(feedforward)  # t of every layer
aust.inspect.remove_translations(feedforward)  # ablate t in place
```

Run `python examples/train.py` from the checkout to fit a sine curve. The
[training example](examples/train.py) uses Optax, `nnx.jit`, and `nnx.value_and_grad`,
then makes a prediction in evaluation mode.

## API reference

`aust.kan(widths, *, rngs, ...)` builds a `Sequential` stack. Inputs have shape
`(..., widths[0])` and outputs have shape `(..., widths[-1])`. For example,
`[128, 512, 128]` preserves a `(batch, tokens, 128)` shape. Each input width
must be divisible by `num_groups` (default 8). Use `num_groups=1` for scalar inputs.
`AUSTLayer` casts inputs to float32. Set `compute_dtype="bfloat16"` to use
bfloat16 matrix operands with float32 accumulation. Basis evaluation stays in float32.

| Argument | Meaning |
|---|---|
| `basis` | `"pau"` (default), `"fourier"`, `"chebyshev"`, `"legendre"`, `"hermite"`, `"taylor"` or `"spline"` |
| `basis_targets` | One start for all layers or one per layer, e.g. `("identity", "silu")`. Default: `"gelu"`. Chebyshev and Legendre start randomly. |
| `basis_options` | Basis constructor keywords, e.g. `{"num_harmonics": 8}` for Fourier |
| `shift` | `"none"` (default), `"linear"`, `"exact"` or `"free"`; see the method table above |
| `translation_init` | `"zero"` (default), `"sprecher"`, `"sprecher_centred"` or `"gs"` for linear and exact shifts |
| `translation_variance_share` | Target variance fraction for Sprecher starts. Defaults to 0.02 for linear or centred starts and 0.05 for ordinary exact starts. |
| `use_bias` | Add a learned output bias (default `False`) |

For a single layer, pass `aust.create_basis(kind, target, num_groups, rngs=...)` to
`aust.AUSTLayer.create(in_features, out_features, basis, rngs=...)`. For exact shifts
without a factorisation, `tile_size` controls how many outputs to evaluate together.

`aust.feedforward(kind, widths, rngs=..., **options)` selects `kan`, `mlp`, `fourier_kan`
(a Fourier series per edge), `mlp_pau` (learned hidden activations) or `gr_pau`
(grouped activations with equal widths). `aust.inspect.aust_layers(model)` returns the
grouped layers. `translations(model)` in the same module returns NumPy arrays.
`remove_translations(model)` and `remove_derivative_terms(model)` modify the model in place.

## Bases

- **`PAU`**: F = P / Q with P = Σ aᵢ xⁱ. The four denominators are the versions of the
  `rational_activations` library:
  - A: Q = 1 + Σ |bⱼ xʲ|
  - B: Q = 1 + |Σ bⱼ xʲ|
  - C: Q = 0.1 + |Σⱼ₌₀ bⱼ xʲ|
  - D: as B, with numerator noise U(1 − δ, 1 + δ) while training

  `shared_coefficients` ties the numerator or denominator across groups, as in KAT.
  `noise_scale > 0` with version A, B or C perturbs P and Q per example and group (Randomised PAU).
  Starts: `"identity"`, `"gelu"`, `"silu"`, `"random"`.
- **`Fourier`**: a₀ + Σₖ aₖ cos(kωx) + bₖ sin(kωx), period 8 (ω = π/4) by default, fitted to a target
  over one period. `"random"` with `frequency=1` is the FR-KAN basis.
- **`OrthogonalPolynomial`**: Chebyshev or Legendre series of tanh(αx), α fixed (1 or 0.5) or learned.
- **`AppellPolynomial`**: Hermite or Taylor series, whose translation factors exactly.
- **`Spline`**: cubic B-spline on a uniform grid, constant outside `domain` (default
  `(-3, 3)`). Set `basis_options={"grid_size": 16}` to use 16 intervals instead of 8.
  Exact shifts evaluate edges in tiles.

Variance-preserving weights use KAT's gain per group, Var[W] = 1 / (in_features E[F_g(x)²]) for
x ~ N(0, 1). The Sprecher initialisation spreads t evenly over [−s, s], with s set so the part of
F′ orthogonal to F carries a chosen share of the output variance.

## CUDA kernels

Fused kernels support version-A PAU without active noise, Fourier, and Appell
(Hermite and Taylor) bases. They compute values and derivatives, plus exact shift
features for Fourier and Appell, with a tiled backward pass after FlashKAT. They are compiled with nvcc on
first use for the GPU that JAX runs on (one library per architecture, so a shared cache works on
mixed clusters) and match the XLA path to float32 rounding (`tests/`). Speed and memory:
[benchmarks/README.md](benchmarks/README.md).

For fused kernels use Linux, an NVIDIA GPU and driver compatible with the selected
toolkit, and a C++17 host compiler supported by nvcc. The `cuda-kernel` extra
combines JAX's CUDA 12 runtime with CUDA 13 compiler packages. With a system toolkit,
install `.[gpu]` and point `CUDA_HOME` at the toolkit root. Set `CUDAHOSTCXX`
to select a host compiler. Compiled libraries live in `~/.cache/aust/cuda`.

By default on both CPU and GPU, `aust` runs on pure JAX / XLA without invoking nvcc. To enable fused CUDA kernels:
- In Python: `aust.set_backend("cuda")`
- In shell, before importing: `export AUST_BACKEND=cuda`
- Per layer: `aust.PAU.create(..., backend="cuda", ...)`
`aust.cuda.available()` checks the GPU and tries to load or compile the kernels.
Unavailable kernels and unsupported configurations fall back to XLA. Check
`basis.uses_cuda()` on PAU, Fourier or Appell instances to confirm selection.

## Development

Use `python -m pip install -e .` for an editable install, or run the locked test
environment with `uv run --locked pytest`. For the CUDA parity tests, use
`uv run --locked --extra cuda-kernel pytest` on a compatible GPU. Run
`uv run --locked ruff check .` and `uv run --locked ruff format --check .` before sharing changes.

## Sources

The PAU and its versions:
- Molina, Schramowski, Kersting. *Padé Activation Units: End-to-end Learning of Flexible
  Activation Functions in Deep Networks.* ICLR 2020.
- Delfosse et al. *Rational Activation Functions*, https://github.com/ml-research/rational_activations.
  The library that defines versions A–D.
- Delfosse, Schramowski, Mundt, Molina, Kersting. *Adaptive Rational Activations to Boost Deep
  Reinforcement Learning.* arXiv:2102.09407.

Group-shared bases, KAN and translated edges:
- Yang, Wang. *Kolmogorov-Arnold Transformer.* ICLR 2025. GR-KAN and its variance-preserving
  initialisation.
- Raffel, Chen. *FlashKAT.* AAAI 2026. The tiled backward of the CUDA kernels.
- Eliasson. *GS-KAN: Parameter-Efficient Kolmogorov-Arnold Networks via Sprecher-Type Shared Basis
  Functions.* arXiv:2512.09084. The translated layer.
- Liu et al. *KAN: Kolmogorov-Arnold Networks.* 2024.

The Fourier basis:
- GistNoesis. *FourierKAN*, https://github.com/GistNoesis/FourierKAN.
- Al Imran, Ishmam. *FourierKAN Outperforms MLP on Text Classification Head Fine-tuning.*
  arXiv:2408.08803.
- Xu et al. *Enhancing Graph Collaborative Filtering with FourierKAN Feature Transformation.*
  CIKM 2025, arXiv:2406.01034.

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.

