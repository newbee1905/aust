"""Speed and memory of every basis, shift and backend, on two layer stacks:

	feedforward  2304 tokens (16 images of 144 patches), widths 128 -> 512 -> 128 (a small ViT FFN)
	probe        256 rows, widths 1536 -> 256 -> 100 (a probe head on DINOv2 features)

Every configuration runs in float32 and in bfloat16 (parameters, inputs and activations; the
CUDA kernels compute in float32 internally and cast at their boundary). For each: median time of a training step (forward, backward, AdamW update) and
of a forward pass, and the scratch memory of the compiled training step (XLA's
memory_analysis, the activations and workspace beyond parameters and inputs).

Usage:
	XLA_PYTHON_CLIENT_PREALLOCATE=false TF_CPP_MIN_LOG_LEVEL=3 uv run python benchmarks/benchmark.py [--output results.json]
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import aust

sizes = {
	"feedforward": dict(rows=2304, widths=[128, 512, 128]),
	"kd_feedforward": dict(rows=65536, widths=[128, 512, 128]),
	"probe": dict(rows=256, widths=[1536, 256, 100]),
}

configurations = [
	("MLP", "mlp", None, None, "xla"),
	("GR-KAN, PAU", "kan", "pau", "none", "cuda"),
	("GR-KAN, PAU", "kan", "pau", "none", "xla"),
	("PAUST", "kan", "pau", "linear", "cuda"),
	("PAUST", "kan", "pau", "linear", "xla"),
	("exact PAUST", "kan", "pau", "exact", "xla"),
	("GF-KAN", "kan", "fourier", "none", "cuda"),
	("GF-KAN", "kan", "fourier", "none", "xla"),
	("Fourier, linear shift", "kan", "fourier", "linear", "cuda"),
	("Fourier, linear shift", "kan", "fourier", "linear", "xla"),
	("FAUST", "kan", "fourier", "exact", "cuda"),
	("FAUST", "kan", "fourier", "exact", "xla"),
	("GR-KAN, Chebyshev", "kan", "chebyshev", "none", "xla"),
	("PAUST, Chebyshev", "kan", "chebyshev", "linear", "xla"),
	("GR-KAN, Hermite", "kan", "hermite", "none", "cuda"),
	("GR-KAN, Hermite", "kan", "hermite", "none", "xla"),
	("HAUST", "kan", "hermite", "linear", "cuda"),
	("HAUST", "kan", "hermite", "linear", "xla"),
	("exact Hermite", "kan", "hermite", "exact", "cuda"),
	("exact Hermite", "kan", "hermite", "exact", "xla"),
]


def build_model(kind, basis, shift, backend, widths, rngs):
	if kind == "mlp":
		return aust.MLP.create(widths, rngs=rngs)
	basis_options = {"backend": backend} if basis in ("pau", "fourier", "hermite") else {}
	weight_init = "variance_preserving" if basis in ("pau", "fourier") else "lecun"
	targets = ("identity", "silu") if basis in ("pau", "fourier") else "random"
	return aust.kan(
		widths,
		basis=basis,
		basis_targets=targets,
		num_groups=8,
		basis_options=basis_options,
		shift=shift,
		weight_init=weight_init,
		rngs=rngs,
	)


def median_milliseconds(function, warmup, iterations):
	for _ in range(warmup):
		jax.block_until_ready(function())
	times = []
	for _ in range(iterations):
		start = time.perf_counter()
		jax.block_until_ready(function())
		times.append(time.perf_counter() - start)
	return 1e3 * float(np.median(times))


def cast_parameters(model, dtype):
	parameters = nnx.state(model, nnx.Param)
	nnx.update(model, jax.tree.map(lambda leaf: leaf.astype(dtype), parameters))


def measure(kind, basis, shift, backend, rows, widths, dtype, warmup, iterations):
	model = build_model(kind, basis, shift, backend, widths, nnx.Rngs(0))
	cast_parameters(model, dtype)
	optimizer = nnx.Optimizer(model, optax.adamw(1e-3), wrt=nnx.Param)
	inputs = jax.random.normal(jax.random.key(0), (rows, widths[0]), dtype)
	targets = jax.random.normal(jax.random.key(1), (rows, widths[-1]), dtype)

	@nnx.jit
	def train_step(model, optimizer, inputs, targets):
		def loss_function(module):
			return jnp.mean((module(inputs) - targets) ** 2)

		loss, grads = nnx.value_and_grad(loss_function)(model)
		optimizer.update(model, grads)
		return loss

	@nnx.jit
	def forward(model, inputs):
		return model(inputs)

	graph, state = nnx.split((model, optimizer))

	@jax.jit
	def pure_train_step(state, inputs, targets):
		module, opt = nnx.merge(graph, state)
		loss = train_step(module, opt, inputs, targets)
		return loss, nnx.state((module, opt))

	memory = pure_train_step.lower(state, inputs, targets).compile().memory_analysis()
	parameters = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(model, nnx.Param)))
	return dict(
		train_step_ms=median_milliseconds(lambda: train_step(model, optimizer, inputs, targets), warmup, iterations),
		forward_ms=median_milliseconds(lambda: forward(model, inputs), warmup, iterations),
		scratch_memory_mb=memory.temp_size_in_bytes / 2**20,
		parameters=int(parameters),
	)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--warmup", type=int, default=10)
	parser.add_argument("--iterations", type=int, default=100)
	parser.add_argument("--dtypes", default="float32,bfloat16")
	parser.add_argument("--output", default=None)
	args = parser.parse_args()
	results = []
	for dtype_name in args.dtypes.split(","):
		for size_name, size in sizes.items():
			benchmark_size(size_name, size, dtype_name, args, results)
	if args.output:
		with open(args.output, "w") as file:
			json.dump({"device": jax.devices()[0].device_kind, "results": results}, file, indent=1)


def benchmark_size(size_name, size, dtype_name, args, results):
	device = jax.devices()[0].device_kind
	print(f"\n{size_name}, {dtype_name}: {size['rows']} rows, widths {size['widths']}, {device}")
	print(f"{'method':24s} {'backend':7s} {'train ms':>9s} {'forward ms':>11s} {'scratch MB':>11s} {'params':>9s}")
	for name, kind, basis, shift, backend in configurations:
		row = dict(size=size_name, dtype=dtype_name, method=name, backend=backend)
		try:
			row.update(
				measure(
					kind,
					basis,
					shift,
					backend,
					size["rows"],
					size["widths"],
					jnp.dtype(dtype_name),
					args.warmup,
					args.iterations,
				)
			)
		except Exception as error:
			row["error"] = str(error).splitlines()[0][:80]
			print(f"{name:24s} {backend:7s} failed: {row['error']}")
			results.append(row)
			continue
		results.append(row)
		print(
			f"{name:24s} {backend:7s} {row['train_step_ms']:9.3f} {row['forward_ms']:11.3f} "
			f"{row['scratch_memory_mb']:11.2f} {row['parameters']:9d}"
		)


if __name__ == "__main__":
	main()
