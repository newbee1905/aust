import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

import aust
from aust import bases, fit
from aust.layers import AUSTLayer

jax.config.update("jax_default_matmul_precision", "highest")

on_gpu = jax.devices()[0].platform == "gpu"

# float32 rounding: CUDA and XLA both sit within ~3e-6 of a float64 reference (relative to the
# largest magnitude of each quantity), so 1e-5 leaves a margin and still catches real bugs.
tolerance = 1e-5


def assert_close(actual, expected):
	actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
	error = np.max(np.abs(actual - expected)) / max(np.max(np.abs(expected)), 1e-30)
	assert error < tolerance, f"relative error {error:.2e} >= {tolerance:.0e}"


def reference_pau(x, numerator, denominator, version):
	"""rational_activations' Rational_PYTORCH_{A,B,C}_F, in numpy."""
	powers = np.stack([x**power for power in range(max(len(numerator), len(denominator) + 1))], 1)
	polynomial = (powers[:, : len(numerator)] * numerator).sum(1)
	if version == "A":
		padded = np.concatenate([[1.0], denominator, np.zeros(powers.shape[1] - len(denominator) - 1)])
		return polynomial / np.abs(powers * padded).sum(1)
	if version == "B":
		return polynomial / (1 + np.abs((powers[:, 1 : len(denominator) + 1] * denominator).sum(1)))
	return polynomial / (0.1 + np.abs((powers[:, : len(denominator)] * denominator).sum(1)))


@pytest.mark.parametrize("version", ["A", "B", "C"])
def test_pau_versions_match_rational_activations(version):
	rng = np.random.default_rng(0)
	numerator, denominator = rng.normal(size=6), rng.normal(size=4)
	x = np.linspace(-3, 3, 101)
	ours = bases.evaluate_rational(
		jnp.asarray(x)[:, None], jnp.asarray(numerator)[None], jnp.asarray(denominator)[None], version
	)
	assert_close(ours[:, 0], reference_pau(x, numerator, denominator, version))


@pytest.mark.parametrize("version", ["A", "B", "C", "D"])
@pytest.mark.parametrize("target", ["gelu", "silu"])
def test_rational_fits(version, target):
	numerator, denominator = fit.rational(target, 6, 4, version)
	x = np.linspace(-3, 3, 601)
	error = fit.evaluate_rational_numpy(x, numerator, denominator, version) - fit.targets[target](x)
	assert np.max(np.abs(error)) < 0.05


@pytest.mark.parametrize("version", ["A", "B", "C"])
def test_identity_start_is_exact(version):
	basis = aust.PAU.create("identity", 4, version=version, backend="xla", rngs=nnx.Rngs(0))
	x = jnp.linspace(-3, 3, 32).reshape(8, 4)
	assert_close(basis(x), x)


def test_fourier_fit_is_close_on_inputs():
	basis = aust.Fourier.create("silu", 2, backend="xla", rngs=nnx.Rngs(0))
	x = jnp.linspace(-2, 2, 64).reshape(32, 2)
	assert float(jnp.max(jnp.abs(basis(x) - jax.nn.silu(x)))) < 0.2


def test_spline_fit_and_derivative():
	basis = aust.Spline.create("silu", 2, rngs=nnx.Rngs(0))
	x = jnp.linspace(-2.9, 2.9, 64).reshape(32, 2)
	assert float(jnp.max(jnp.abs(basis(x) - jax.nn.silu(x)))) < 1e-3
	value, derivative = basis.value_and_derivative(x)
	finite_difference = (basis(x + 1e-3) - basis(x - 1e-3)) / 2e-3
	assert float(jnp.max(jnp.abs(derivative - finite_difference))) < 1e-2
	# Clamped: constant outside the grid.
	assert float(jnp.max(jnp.abs(basis.value_and_derivative(jnp.full((1, 2), 5.0))[1]))) == 0.0


def make_basis(kind, backend="xla"):
	rngs = nnx.Rngs(0)
	if kind == "fourier":
		return aust.Fourier.create("silu", 4, backend=backend, rngs=rngs)
	if kind in ("hermite", "taylor"):
		return aust.AppellPolynomial.create(kind, 4, degree=4, rngs=rngs)
	if kind in ("chebyshev", "legendre"):
		return aust.OrthogonalPolynomial.create(kind, 4, input_norm="tanh_learnable_alpha", rngs=rngs)
	if kind == "spline":
		return aust.Spline.create("silu", 4, rngs=rngs)
	return aust.PAU.create("gelu", 4, backend=backend, rngs=rngs)


all_bases = ["pau", "fourier", "hermite", "taylor", "chebyshev", "legendre", "spline"]


@pytest.mark.parametrize("kind", all_bases)
def test_zero_translation_is_gr_kan(kind):
	x = jax.random.normal(jax.random.key(1), (5, 16))
	outputs = {}
	for shift in ("none", "linear", "exact"):
		layer = AUSTLayer.create(16, 12, make_basis(kind), shift=shift, rngs=nnx.Rngs(3))
		outputs[shift] = layer(x)
	assert_close(outputs["linear"], outputs["none"])
	assert_close(outputs["exact"], outputs["none"])


@pytest.mark.parametrize("kind", ["fourier", "hermite", "taylor"])
def test_factored_exact_equals_tiled(kind):
	layer = AUSTLayer.create(16, 24, make_basis(kind), shift="exact", tile_size=5, rngs=nnx.Rngs(0))
	layer.translation.raw[...] = jnp.linspace(-1.5, 1.5, 24)
	x = jax.random.normal(jax.random.key(1), (3, 16))
	assert_close(layer(x), layer.exact_tiled(x, layer.weight[...]))


def test_linear_error_is_second_order():
	errors = []
	for scale in (0.1, 0.05):
		translation = scale * jnp.linspace(-1, 1, 8)
		linear = AUSTLayer.create(16, 8, make_basis("pau"), shift="linear", rngs=nnx.Rngs(0))
		exact = AUSTLayer.create(16, 8, make_basis("pau"), shift="exact", rngs=nnx.Rngs(0))
		linear.translation.raw[...] = jnp.arctanh(translation)
		exact.translation.raw[...] = translation
		x = jax.random.normal(jax.random.key(1), (4, 16))
		errors.append(float(jnp.max(jnp.abs(linear(x) - exact(x)))))
	assert 3.0 < errors[0] / errors[1] < 5.0


@pytest.mark.parametrize("shift", ["linear", "exact"])
def test_sprecher_init_preserves_variance(shift):
	basis = aust.PAU.create("gelu", 8, backend="xla", rngs=nnx.Rngs(0))
	layer = AUSTLayer.create(512, 256, basis, shift=shift, translation_init="sprecher", rngs=nnx.Rngs(1))
	assert float(jnp.max(jnp.abs(layer.translation()))) > 0.2
	output = layer(jax.random.normal(jax.random.key(2), (512, 512)))
	assert 0.8 < float(jnp.var(output)) < 1.25


@pytest.mark.parametrize("shift", ["linear", "exact"])
def test_centred_sprecher_init_hits_novelty_share(shift):
	basis = aust.PAU.create("silu", 8, backend="xla", rngs=nnx.Rngs(0))
	layer = AUSTLayer.create(512, 64, basis, shift=shift, translation_init="sprecher_centred", rngs=nnx.Rngs(1))
	share = float(jnp.var(layer.translation()) * jnp.mean(basis.novelty_constant()))
	assert abs(share - 0.02) < 1e-4
	output = layer(jax.random.normal(jax.random.key(2), (512, 512)))
	assert 0.8 < float(jnp.var(output)) < 1.25


def test_shared_numerator_gets_summed_gradient():
	basis = aust.PAU.create("gelu", 4, shared_coefficients="numerator", backend="xla", rngs=nnx.Rngs(0))
	assert basis.numerator.shape == (1, 6) and basis.denominator.shape == (4, 4)
	grads = nnx.grad(lambda module: jnp.sum(module(jnp.ones((2, 8)))))(basis)
	assert grads["numerator"][...].shape == (1, 6)


def test_noise_only_in_training():
	basis = aust.PAU.create("gelu", 2, noise_scale=0.1, version="D", rngs=nnx.Rngs(0, noise=1))
	x = jnp.ones((3, 4))
	assert not np.allclose(basis(x), basis(x))
	basis.eval()
	assert_close(basis(x), basis(x))


def test_free_derivative_starts_as_gr_kan():
	x = jax.random.normal(jax.random.key(0), (4, 16))
	free = AUSTLayer.create(16, 8, make_basis("pau"), shift="free", rngs=nnx.Rngs(0))
	plain = AUSTLayer.create(16, 8, make_basis("pau"), rngs=nnx.Rngs(0))
	assert_close(free(x), plain(x))


def kernel_outputs(basis, method, x):
	if method == "value":
		return (basis(x),)
	if method == "value_and_derivative":
		return basis.value_and_derivative(x)
	return (basis.shift_features(x),)


def kernel_loss(basis, method, x, weights):
	outputs = kernel_outputs(basis, method, x)
	return sum(jnp.sum(output * weight) for output, weight in zip(outputs, weights, strict=True))


kernel_cases = [
	("pau", "value", dict(shared_coefficients=None)),
	("pau", "value", dict(shared_coefficients="numerator")),
	("pau", "value_and_derivative", dict(shared_coefficients=None)),
	("pau", "value_and_derivative", dict(shared_coefficients="denominator", num_numerator_coeffs=12)),
	("fourier", "value", dict(num_harmonics=5)),
	("fourier", "value_and_derivative", dict(num_harmonics=5)),
	("fourier", "shift_features", dict(num_harmonics=5)),
	("fourier", "shift_features", dict(num_harmonics=20)),
	("hermite", "value", dict(degree=5)),
	("hermite", "value_and_derivative", dict(degree=5)),
	("hermite", "shift_features", dict(degree=5)),
	("hermite", "value_and_derivative", dict(degree=12)),
	("taylor", "value_and_derivative", dict(degree=5)),
	("taylor", "shift_features", dict(degree=9)),
]


@pytest.mark.skipif(not on_gpu, reason="needs a GPU")
@pytest.mark.parametrize("input_shape", [(3, 70, 64), (5000, 24)])
@pytest.mark.parametrize("kind,method,options", kernel_cases)
def test_cuda_matches_flax(kind, method, options, input_shape):
	"""Outputs and gradients (x and every coefficient) of each CUDA kernel against the XLA path."""
	from aust import cuda

	assert cuda.available()
	target = "random" if kind == "pau" and options.get("num_numerator_coeffs") else "silu"
	cuda_basis = aust.create_basis(kind, target, 8, backend="cuda", rngs=nnx.Rngs(0), **options)
	flax_basis = aust.create_basis(kind, target, 8, backend="xla", rngs=nnx.Rngs(0), **options)
	x = 2.5 * jax.random.normal(jax.random.key(0), input_shape)
	outputs = kernel_outputs(flax_basis, method, x)
	weights = [jax.random.normal(jax.random.key(i + 1), output.shape) for i, output in enumerate(outputs)]
	for cuda_output, flax_output in zip(kernel_outputs(cuda_basis, method, x), outputs, strict=True):
		assert_close(cuda_output, flax_output)

	def gradients(basis):
		return jax.grad(lambda module, inputs: kernel_loss(module, method, inputs, weights), argnums=(0, 1))(basis, x)

	(cuda_params, cuda_x), (flax_params, flax_x) = gradients(cuda_basis), gradients(flax_basis)
	assert_close(cuda_x, flax_x)
	for name in ("numerator", "denominator", "cos_coeffs", "sin_coeffs", "series_coeffs"):
		if hasattr(flax_basis, name):
			assert_close(getattr(cuda_params, name)[...], getattr(flax_params, name)[...])


@pytest.mark.skipif(not on_gpu, reason="needs a GPU")
@pytest.mark.parametrize("kind", ["fourier", "hermite"])
@pytest.mark.parametrize("shift", ["none", "linear", "exact"])
def test_cuda_layer_matches_flax(kind, shift):
	x = jax.random.normal(jax.random.key(0), (32, 64))
	results = []
	for backend in ("cuda", "xla"):
		options = dict(num_harmonics=5) if kind == "fourier" else dict(degree=5)
		basis = aust.create_basis(kind, "silu", 8, backend=backend, rngs=nnx.Rngs(0), **options)
		layer = AUSTLayer.create(
			64, 48, basis, shift=shift, translation_init="sprecher" if shift != "none" else "zero", rngs=nnx.Rngs(1)
		)
		loss, grads = nnx.value_and_grad(lambda module: jnp.sum(jnp.sin(module(x))))(layer)
		results.append((loss, grads))
	assert_close(results[0][0], results[1][0])
	for cuda_leaf, flax_leaf in zip(jax.tree.leaves(results[0][1]), jax.tree.leaves(results[1][1]), strict=True):
		assert_close(cuda_leaf, flax_leaf)


feedforward_cases = [
	("mlp", {}),
	("mlp_pau", dict(num_groups=8)),
	("gr_pau", dict(num_groups=8)),
	("kan", dict(basis="pau", basis_targets=("identity", "silu"), shift="linear", translation_init="sprecher")),
	("kan", dict(basis="fourier", basis_targets=("identity", "silu"), shift="exact")),
	("kan", dict(basis="chebyshev", weight_init="lecun", basis_options=dict(input_norm="tanh_learnable_alpha"))),
]


@pytest.mark.parametrize("kind,options", feedforward_cases)
def test_feedforward_trains(kind, options):
	widths = [32, 32, 32] if kind == "gr_pau" else [32, 64, 32]
	model = aust.feedforward(kind, widths, rngs=nnx.Rngs(0), **options)
	optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)

	inputs = jax.random.normal(jax.random.key(0), (16, 32))

	@nnx.jit
	def train_step(model, optimizer):
		loss, grads = nnx.value_and_grad(lambda module: jnp.mean(module(inputs) ** 2))(model)
		optimizer.update(model, grads)

		return loss

	first_loss = float(train_step(model, optimizer))
	for _ in range(20):
		last_loss = float(train_step(model, optimizer))

	assert np.isfinite(last_loss) and last_loss < first_loss


def test_remove_translations():
	feedforward = aust.kan([16, 32, 16], shift="linear", translation_init="sprecher", rngs=nnx.Rngs(0))
	assert np.abs(np.concatenate(aust.inspect.translations(feedforward))).max() > 0

	aust.inspect.remove_translations(feedforward)

	assert np.abs(np.concatenate(aust.inspect.translations(feedforward))).max() == 0


def test_fourier_kan_matches_per_edge_sum():
	layer = aust.FourierKANLayer.create(6, 4, num_harmonics=3, rngs=nnx.Rngs(0))
	layer.bias[...] = jnp.arange(4.0)
	x = jax.random.normal(jax.random.key(1), (5, 6))

	coefficients = layer.coefficients[...]
	harmonics = jnp.arange(1, 4)[:, None, None]
	angle = harmonics * x.T[None, :, :]
	expected = jnp.einsum("kpb,kpq->bq", jnp.cos(angle), coefficients[0])
	expected = expected + jnp.einsum("kpb,kpq->bq", jnp.sin(angle), coefficients[1]) + jnp.arange(4.0)

	assert_close(layer(x), expected)


@pytest.mark.parametrize("family", ["hermite", "taylor"])
def test_appell_fit_is_close_on_inputs(family):
	basis = aust.AppellPolynomial.create(family, 2, target="silu", degree=5, rngs=nnx.Rngs(0))
	x = jnp.linspace(-2.0, 2.0, 101)[:, None] * jnp.ones((1, 2))

	assert float(jnp.max(jnp.abs(basis(x) - jax.nn.silu(x)))) < 0.03


@pytest.mark.parametrize("family", ["hermite", "taylor"])
def test_appell_derivative_matches_jvp(family):
	basis = aust.AppellPolynomial.create(family, 4, target="random", degree=5, rngs=nnx.Rngs(0))
	x = jax.random.normal(jax.random.key(1), (16, 8))

	value, derivative = basis.value_and_derivative(x)
	expected_value, expected_derivative = bases.Basis.value_and_derivative(basis, x)

	assert_close(value, expected_value)
	assert_close(derivative, expected_derivative)
