"""y_q = sum_p weight[p, q] F_g(p)(x_p + t_q), where `shift` sets how the translation t enters:

"none"    t = 0: GR-KAN (Yang and Wang, ICLR 2025), or GF-KAN with a Fourier basis.
"linear"  first order, F(x) W + t * (F'(x) W): PAUST.
"exact"   every translated edge: GS-KAN's layer (Eliasson, arXiv:2512.09084) with
          group-shared bases. A basis with an exact translation form (Fourier: FAUST,
          Hermite, Taylor) uses one matrix product of inner size rank * in_features;
          the others evaluate all in_features * out_features edges in tiles.
"free"    F(x) W + F'(x) V with an unconstrained V, the bound on what the first-order
          term can add.
"""

from typing import Self

import jax
import jax.numpy as jnp
from flax import nnx

from .bases import Basis, group_index

shift_modes = ("none", "linear", "exact", "free")


def matmul(x, weight, compute_dtype=None):
	"""x @ weight; with a compute_dtype such as "bfloat16", both operands are cast to it and the
	product accumulates in float32."""
	if compute_dtype is None:
		return x @ weight

	dtype = jnp.dtype(compute_dtype)

	return jnp.matmul(x.astype(dtype), weight.astype(dtype), preferred_element_type=jnp.float32)


@nnx.dataclass
class Translation(nnx.Module):
	"""t = bound * tanh(raw), or t = raw when bound is None."""

	raw: nnx.Param
	bound: float | None = nnx.static(default=None)

	@classmethod
	def create(cls, initial_translation, bound=None):
		if bound is None:
			return cls(nnx.Param(initial_translation), None)

		if float(jnp.max(jnp.abs(initial_translation))) >= bound:
			raise ValueError(f"initial translations exceed the bound {bound}")

		return cls(nnx.Param(jnp.arctanh(initial_translation / bound)), bound)

	def __call__(self):
		if self.bound is None:
			return self.raw[...]

		return self.bound * jnp.tanh(self.raw[...])


def initial_weight(key, basis, in_features, out_features, weight_init):
	""" "variance_preserving": Var[W_pq] = 1 / (in_features E[F_g(p)^2]), KAT's gain per group.
	"lecun": 1 / in_features. A float gives N(0, value^2)."""
	normal = jax.random.normal(key, (in_features, out_features))

	if weight_init == "lecun":
		return normal / jnp.sqrt(in_features)

	if weight_init == "variance_preserving":
		mean_square = basis.second_moments()[0]
		groups = group_index(in_features, basis.num_groups)

		return normal / jnp.sqrt(in_features * mean_square[groups])[:, None]

	return float(weight_init) * normal


def sprecher_translation(basis, weight, out_features, variance_share, shift, weight_init, centred=False):
	"""t_q evenly over [-s, s]. Uncentred: s gives the part of F' orthogonal to F a share
	`variance_share` of the output variance (s = 0.36 for the SiLU fit at 0.02). Centred: s gives
	the part that no layer with one shared feature and a bias can reproduce, N1 = Var(t) kappa(F),
	that share (s = 0.77 at 0.02); Var(t) is that of the evenly spaced t_q, s^2 (n + 1) / (3 (n - 1)).
	A variance-preserving weight is rescaled per column so every output keeps the variance it has
	at t = 0."""
	value_square, derivative_square, value_derivative = basis.second_moments()

	if centred:
		points = max(out_features, 2)
		spread = jnp.sqrt(3.0 * variance_share * (points - 1) / ((points + 1) * jnp.mean(basis.novelty_constant())))
	else:
		orthogonal_share = (derivative_square - value_derivative**2 / value_square) / value_square
		spread = jnp.sqrt(3.0 * variance_share / jnp.mean(orthogonal_share))

	if out_features > 1:
		translation = spread * jnp.linspace(-1.0, 1.0, out_features)
	else:
		translation = jnp.zeros((1,))

	if weight_init != "variance_preserving":
		return translation, weight

	if shift == "exact":
		coefficients = basis.coefficients()
		inputs = basis.gain_inputs()

		def column_moment(offset):
			return jnp.mean(basis.evaluate(inputs + offset, *coefficients) ** 2, 0)

		shifted_square = jax.vmap(column_moment)(translation)
	else:
		shifted_square = (
			value_square[None]
			+ 2 * translation[:, None] * value_derivative[None]
			+ translation[:, None] ** 2 * derivative_square[None]
		)

	column_scale = jnp.sqrt(jnp.mean(shifted_square / value_square[None], 1))

	return translation, weight / column_scale[None, :]


def initial_translation(basis, weight, out_features, shift, weight_init, translation_init, variance_share, key):
	"""translation_init: "zero", "sprecher", "sprecher_centred" (see sprecher_translation) or "gs"
	(|N(0, 0.1^2)|, GS-KAN's start). Returns the translation and the weight, rescaled for the
	Sprecher starts."""
	if translation_init == "zero":
		return jnp.zeros((out_features,)), weight

	if translation_init == "gs":
		return jnp.abs(0.1 * jax.random.normal(key, (out_features,))), weight

	if translation_init == "sprecher":
		if variance_share is None:
			variance_share = 0.02 if shift == "linear" else 0.05

		return sprecher_translation(basis, weight, out_features, variance_share, shift, weight_init)

	if translation_init == "sprecher_centred":
		# One share for both shift modes, so first-order and exact layers start from the same spread.
		if variance_share is None:
			variance_share = 0.02

		return sprecher_translation(basis, weight, out_features, variance_share, shift, weight_init, centred=True)

	raise ValueError(f"unknown translation_init {translation_init!r}")


@nnx.dataclass
class AUSTLayer(nnx.Module):
	basis: nnx.Module
	weight: nnx.Param
	translation: Translation | None = nnx.data(default=None)
	derivative_weight: nnx.Param | None = nnx.data(default=None)
	bias: nnx.Param | None = nnx.data(default=None)
	shift: str = nnx.static(default="none")
	tile_size: int = nnx.static(default=128)
	compute_dtype: str | None = nnx.static(default=None)

	@classmethod
	def create(
		cls,
		in_features: int,
		out_features: int,
		basis: Basis,
		*,
		shift: str = "none",
		weight_init: str = "variance_preserving",
		translation_init: str = "zero",
		translation_variance_share: float | None = None,
		translation_bound: str | float | None = "auto",
		use_bias: bool = False,
		tile_size: int = 128,
		compute_dtype: str | None = None,
		rngs: nnx.Rngs,
	) -> Self:
		"""translation_bound: "auto" bounds the linear shift by tanh to (-1, 1) and leaves the
		exact shift unbounded. compute_dtype: the dtype of the matrix products ("bfloat16"), which
		accumulate in float32; the basis is always evaluated in float32."""
		if shift not in shift_modes:
			raise ValueError(f"unknown shift {shift!r}, expected one of {shift_modes}")

		key = rngs.params()
		weight = initial_weight(key, basis, in_features, out_features, weight_init)

		translation = None
		if shift in ("linear", "exact"):
			# The translation key is derived from the weight key rather than drawn from rngs, so a
			# translated layer draws as many keys as an untranslated one and every later layer
			# starts from the same weights at the same seed.
			values, weight = initial_translation(
				basis,
				weight,
				out_features,
				shift,
				weight_init,
				translation_init,
				translation_variance_share,
				jax.random.fold_in(key, 1),
			)

			bound = translation_bound
			if bound == "auto":
				bound = 1.0 if shift == "linear" else None

			translation = Translation.create(values, bound)

		derivative_weight = None
		if shift == "free":
			derivative_weight = nnx.Param(jnp.zeros((in_features, out_features)))

		bias = None
		if use_bias:
			bias = nnx.Param(jnp.zeros((out_features,)))

		return cls(basis, nnx.Param(weight), translation, derivative_weight, bias, shift, tile_size, compute_dtype)

	def __call__(self, x: jax.Array) -> jax.Array:
		weight = self.weight[...]
		x = x.astype(jnp.float32)
		dtype = self.compute_dtype

		if self.shift == "none":
			output = matmul(self.basis(x), weight, dtype)
		elif self.shift == "linear":
			value, derivative = self.basis.value_and_derivative(x)
			output = matmul(value, weight, dtype) + self.translation() * matmul(derivative, weight, dtype)
		elif self.shift == "free":
			value, derivative = self.basis.value_and_derivative(x)
			output = matmul(value, weight, dtype) + matmul(derivative, self.derivative_weight[...], dtype)
		elif self.basis.shift_rank() is not None:
			output = self.exact_factored(x, weight)
		else:
			output = self.exact_tiled(x, weight)

		if self.bias is not None:
			output = output + self.bias[...]

		return output

	def exact_factored(self, x, weight):
		features = self.basis.shift_features(x)
		rank = features.shape[-2]

		folded = self.basis.shift_weights(self.translation())[:, None, :] * weight[None]

		return matmul(features.reshape(*x.shape[:-1], -1), folded.reshape(rank * x.shape[-1], -1), self.compute_dtype)

	def exact_tiled(self, x, weight):
		in_features, out_features = weight.shape
		tile_size = min(self.tile_size, out_features)
		num_tiles = -(-out_features // tile_size)
		padding = num_tiles * tile_size - out_features

		translation_tiles = jnp.pad(self.translation(), (0, padding)).reshape(num_tiles, tile_size)
		weight_tiles = jnp.pad(weight, ((0, 0), (0, padding))).T.reshape(num_tiles, tile_size, in_features)

		basis = self.basis
		noise_key = basis.noise_key()
		noisy = noise_key is not None
		tile_keys = jax.random.split(noise_key if noisy else jax.random.key(0), num_tiles)
		clean_coefficients = basis.coefficients()

		@jax.checkpoint
		def one_tile(tile):
			translation, tile_weight, tile_key = tile
			coefficients = basis.coefficients(tile_key) if noisy else clean_coefficients

			shifted = basis.evaluate(x[..., None, :] + translation[:, None], *coefficients)

			return jnp.sum(shifted * tile_weight, -1)

		tiles = jax.lax.map(one_tile, (translation_tiles, weight_tiles, tile_keys))
		output = jnp.moveaxis(tiles, 0, -2)

		return output.reshape(*output.shape[:-2], num_tiles * tile_size)[..., :out_features]


@nnx.dataclass
class GroupActivation(nnx.Module):
	"""y_p = F_g(p)(x_p): the grouped activation alone (GR-PAU with a PAU basis)."""

	basis: nnx.Module

	def __call__(self, x):
		return self.basis(x)


@nnx.dataclass
class FourierKANLayer(nnx.Module):
	"""FourierKAN (github.com/GistNoesis/FourierKAN, NaiveFourierKANLayer at ef80791): its own
	Fourier series on every edge, y_q = sum_p sum_k a_kpq cos(k x_p) + b_kpq sin(k x_p) + c_q,
	k = 1..num_harmonics. Coefficients start at N(0, 1) / sqrt(in_features * num_harmonics), so a
	unit-variance input gives a unit-variance output; 2 * num_harmonics * in_features *
	out_features parameters."""

	coefficients: nnx.Param
	bias: nnx.Param | None = nnx.data(default=None)

	@classmethod
	def create(
		cls, in_features: int, out_features: int, *, num_harmonics: int = 5, use_bias: bool = True, rngs: nnx.Rngs
	) -> Self:
		shape = (2, num_harmonics, in_features, out_features)
		coefficients = jax.random.normal(rngs.params(), shape) / jnp.sqrt(in_features * num_harmonics)

		bias = nnx.Param(jnp.zeros((out_features,))) if use_bias else None

		return cls(nnx.Param(coefficients), bias)

	def __call__(self, x):
		coefficients = self.coefficients[...]
		_, num_harmonics, in_features, out_features = coefficients.shape

		angle = x[..., None, :] * jnp.arange(1, num_harmonics + 1, dtype=x.dtype)[:, None]
		features = jnp.stack([jnp.cos(angle), jnp.sin(angle)], -3)

		output = features.reshape(*x.shape[:-1], -1) @ coefficients.reshape(-1, out_features)

		if self.bias is not None:
			output = output + self.bias[...]

		return output
