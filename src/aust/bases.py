"""Group-shared bases F_g, one per group of in_features / num_groups input channels.

Every basis splits into `coefficients(noise_key, batch_shape)`, which returns its arrays
(with coefficient noise when a key is given), and `evaluate(x, *coefficients)`, a pure
function that layers can call inside jax transforms. Bases with an exact translation form
also define `shift_features(x)`, shaped (..., rank, in_features), and `shift_weights(translation)`,
with F(x + t) = sum_r shift_weights(t)[r] * shift_features(x)[..., r, :].

Sources:
    PAU          Molina et al., "Pade Activation Units", ICLR 2020. Versions A-D follow
                 github.com/ml-research/rational_activations (Delfosse et al.); grouping
                 follows GR-KAN / KAT (Yang and Wang, ICLR 2025).
    Fourier      FourierKAN (github.com/GistNoesis/FourierKAN), FR-KAN (Al Imran and Ishmam,
                 arXiv:2408.08803), FourierKAN-GCF (Xu et al., arXiv:2406.01034). The period
                 and the fitted start are ours.
    OrthogonalPolynomial, AppellPolynomial
                 Chebyshev, Legendre, Hermite and Taylor KAN bases.
"""

import math
from typing import Self

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from . import cuda, fit

# A NumPy array, so that importing aust does not start a JAX backend (data-loader workers import it).
gain_sample = np.random.default_rng(0).normal(size=8192).astype(np.float32)


def group_index(num_features, num_groups):
	if num_features % num_groups:
		raise ValueError(f"{num_features} features do not split into {num_groups} groups")

	return jnp.arange(num_features) // (num_features // num_groups)


class Basis(nnx.Module):
	def noise_key(self):
		return None

	def coefficients(self, noise_key=None, batch_shape=()):
		raise NotImplementedError

	def evaluate(self, x, *coefficients):
		raise NotImplementedError

	def __call__(self, x: jax.Array) -> jax.Array:
		coefficients = self.coefficients(self.noise_key(), x.shape[:-1])

		return self.evaluate(x, *coefficients)

	def value_and_derivative(self, x):
		coefficients = self.coefficients(self.noise_key(), x.shape[:-1])

		return jax.jvp(lambda inputs: self.evaluate(inputs, *coefficients), (x,), (jnp.ones_like(x),))

	def shift_rank(self):
		return None

	def gain_inputs(self):
		return jnp.broadcast_to(gain_sample[:, None], (gain_sample.shape[0], self.num_groups))

	def second_moments(self):
		"""E[F_g^2], E[F_g'^2] and E[F_g F_g'] for x ~ N(0, 1), one value per group."""
		coefficients = self.coefficients()
		inputs = self.gain_inputs()

		value, derivative = jax.jvp(
			lambda points: self.evaluate(points, *coefficients),
			(inputs,),
			(jnp.ones_like(inputs),),
		)

		return jnp.mean(value**2, 0), jnp.mean(derivative**2, 0), jnp.mean(value * derivative, 0)

	def novelty_constant(self):
		"""kappa(F) = (Var F Var F' - Cov(F, F')^2) / (Var F)^2 for x ~ N(0, 1), one value per group:
		the share of Var F that a unit-variance shift adds outside span{1, F}."""
		coefficients = self.coefficients()
		inputs = self.gain_inputs()

		value, derivative = jax.jvp(
			lambda points: self.evaluate(points, *coefficients),
			(inputs,),
			(jnp.ones_like(inputs),),
		)

		value = value - jnp.mean(value, 0)
		derivative = derivative - jnp.mean(derivative, 0)
		value_variance = jnp.mean(value**2, 0)
		covariance = jnp.mean(value * derivative, 0)

		return (value_variance * jnp.mean(derivative**2, 0) - covariance**2) / value_variance**2


def evaluate_rational(x, numerator, denominator, version):
	groups = group_index(x.shape[-1], numerator.shape[-2])
	numerator = numerator[..., groups, :]
	denominator = denominator[..., groups, :]

	polynomial = numerator[..., -1]
	for index in range(numerator.shape[-1] - 2, -1, -1):
		polynomial = polynomial * x + numerator[..., index]

	if version == "A":
		abs_x = jnp.abs(x)
		safe_sum = jnp.abs(denominator[..., -1])
		for index in range(denominator.shape[-1] - 2, -1, -1):
			safe_sum = safe_sum * abs_x + jnp.abs(denominator[..., index])

		return polynomial / (safe_sum * abs_x + 1.0)

	inner = denominator[..., -1]
	for index in range(denominator.shape[-1] - 2, -1, -1):
		inner = inner * x + denominator[..., index]

	if version == "C":
		return polynomial / (0.1 + jnp.abs(inner))

	return polynomial / (1.0 + jnp.abs(inner * x))


@nnx.dataclass
class PAU(Basis):
	"""F = P / Q. version A: Q = 1 + sum |b_j x^j|; B: Q = 1 + |sum b_j x^j|;
	C: Q = 0.1 + |sum_{j>=0} b_j x^j|; D: B with numerator noise while training."""

	numerator: nnx.Param
	denominator: nnx.Param
	num_groups: int = nnx.static()
	version: str = nnx.static(default="A")
	noise_scale: float = nnx.static(default=0.0)
	backend: str = nnx.static(default="auto")
	noise_rngs: nnx.Rngs | None = nnx.data(default=None)
	deterministic: bool = nnx.static(default=False)

	@classmethod
	def create(
		cls,
		target: str = "gelu",
		num_groups: int = 8,
		*,
		num_numerator_coeffs: int = 6,
		num_denominator_coeffs: int = 4,
		version: str = "A",
		shared_coefficients: str | None = None,
		noise_scale: float = 0.0,
		backend: str = "auto",
		rngs: nnx.Rngs,
	) -> Self:
		if version not in ("A", "B", "C", "D"):
			raise ValueError(f"unknown PAU version {version!r}")

		numerator_rows = 1 if shared_coefficients == "numerator" else num_groups
		denominator_rows = 1 if shared_coefficients == "denominator" else num_groups

		if target == "random":
			numerator = 0.1 * jax.random.normal(rngs.params(), (numerator_rows, num_numerator_coeffs))
			denominator = 0.1 * jax.random.normal(rngs.params(), (denominator_rows, num_denominator_coeffs))
		else:
			numerator_fit, denominator_fit = fit.rational(target, num_numerator_coeffs, num_denominator_coeffs, version)
			numerator = jnp.tile(jnp.asarray(numerator_fit, jnp.float32), (numerator_rows, 1))
			denominator = jnp.tile(jnp.asarray(denominator_fit, jnp.float32), (denominator_rows, 1))

		noise_rngs = nnx.Rngs(noise=rngs.noise()) if noise_scale > 0 else None

		return cls(
			nnx.Param(numerator),
			nnx.Param(denominator),
			num_groups,
			version,
			noise_scale,
			backend,
			noise_rngs,
		)

	def noise_key(self):
		if self.noise_scale > 0 and not self.deterministic:
			return self.noise_rngs.noise()

		return None

	def coefficients(self, noise_key=None, batch_shape=()):
		numerator = jnp.broadcast_to(self.numerator[...], (self.num_groups, self.numerator.shape[-1]))
		denominator = jnp.broadcast_to(self.denominator[...], (self.num_groups, self.denominator.shape[-1]))

		if noise_key is None:
			return numerator, denominator

		numerator_key, denominator_key = jax.random.split(noise_key)

		numerator_noise = jax.random.uniform(numerator_key, (*batch_shape, *numerator.shape), minval=-1, maxval=1)
		numerator = numerator * (1 + self.noise_scale * numerator_noise)

		if self.version != "D":
			denominator_noise = jax.random.uniform(
				denominator_key,
				(*batch_shape, *denominator.shape),
				minval=-1,
				maxval=1,
			)
			denominator = denominator * (1 + self.noise_scale * denominator_noise)

		return numerator, denominator

	def evaluate(self, x, numerator, denominator):
		return evaluate_rational(x, numerator, denominator, self.version)

	def uses_cuda(self):
		if self.version != "A" or self.backend == "xla" or self.noise_key() is not None:
			return False

		if max(self.numerator.shape[-1], self.denominator.shape[-1]) > cuda.max_capacity:
			return False

		if self.backend == "cuda":
			return cuda.available()

		return cuda.is_kernel_enabled() and cuda.available()

	def __call__(self, x):
		if self.uses_cuda():
			return cuda.rational_value(x, *self.coefficients())

		return super().__call__(x)

	def value_and_derivative(self, x):
		if self.uses_cuda():
			return cuda.rational_value_and_derivative(x, *self.coefficients())

		return super().value_and_derivative(x)


@nnx.dataclass
class Fourier(Basis):
	"""F = a_0 + sum_k a_k cos(k w x) + b_k sin(k w x), with period 2 pi / w."""

	cos_coeffs: nnx.Param
	sin_coeffs: nnx.Param
	num_groups: int = nnx.static()
	frequency: float = nnx.static(default=math.pi / 4)
	backend: str = nnx.static(default="auto")

	@classmethod
	def create(
		cls,
		target: str = "identity",
		num_groups: int = 8,
		*,
		num_harmonics: int = 5,
		frequency: float = math.pi / 4,
		backend: str = "auto",
		rngs: nnx.Rngs,
	) -> Self:
		if target == "random":
			cos_coeffs = 0.1 * jax.random.normal(rngs.params(), (num_groups, num_harmonics + 1))
			sin_coeffs = 0.1 * jax.random.normal(rngs.params(), (num_groups, num_harmonics))
		else:
			cos_fit, sin_fit = fit.fourier(target, num_harmonics, frequency)
			cos_coeffs = jnp.tile(jnp.asarray(cos_fit, jnp.float32), (num_groups, 1))
			sin_coeffs = jnp.tile(jnp.asarray(sin_fit, jnp.float32), (num_groups, 1))

		return cls(nnx.Param(cos_coeffs), nnx.Param(sin_coeffs), num_groups, float(frequency), backend)

	def coefficients(self, noise_key=None, batch_shape=()):
		return self.cos_coeffs[...], self.sin_coeffs[...]

	def evaluate(self, x, cos_coeffs, sin_coeffs):
		groups = group_index(x.shape[-1], self.num_groups)
		angle = x[..., None] * (jnp.arange(1, cos_coeffs.shape[-1]) * self.frequency)

		terms = cos_coeffs[groups, 1:] * jnp.cos(angle) + sin_coeffs[groups] * jnp.sin(angle)

		return cos_coeffs[groups, 0] + jnp.sum(terms, -1)

	def uses_cuda(self):
		if self.backend == "xla":
			return False

		if self.sin_coeffs.shape[-1] > cuda.max_capacity:
			return False

		if self.backend == "cuda":
			return cuda.available()

		return cuda.is_kernel_enabled() and cuda.available()

	def __call__(self, x):
		if self.uses_cuda():
			return cuda.fourier_value(x, *self.coefficients(), self.frequency)

		return super().__call__(x)

	def value_and_derivative(self, x):
		if self.uses_cuda():
			return cuda.fourier_value_and_derivative(x, *self.coefficients(), self.frequency)

		return super().value_and_derivative(x)

	def shift_rank(self):
		return 2 * self.sin_coeffs.shape[-1] + 1

	def shift_features(self, x):
		"""[a_0, F_k, G_k] with F_k = a_k cos + b_k sin and G_k = b_k cos - a_k sin."""
		if self.uses_cuda():
			return cuda.fourier_shift_features(x, *self.coefficients(), self.frequency)

		return self.shift_features_xla(x)

	def shift_features_xla(self, x):
		cos_coeffs, sin_coeffs = self.coefficients()
		groups = group_index(x.shape[-1], self.num_groups)

		angle = x[..., None] * (jnp.arange(1, cos_coeffs.shape[-1]) * self.frequency)
		cos_angle, sin_angle = jnp.cos(angle), jnp.sin(angle)

		constant = jnp.broadcast_to(cos_coeffs[groups, :1], (*x.shape, 1))
		even = cos_coeffs[groups, 1:] * cos_angle + sin_coeffs[groups] * sin_angle
		odd = sin_coeffs[groups] * cos_angle - cos_coeffs[groups, 1:] * sin_angle

		return jnp.swapaxes(jnp.concatenate([constant, even, odd], -1), -1, -2)

	def shift_weights(self, translation):
		angle = jnp.arange(1, self.cos_coeffs.shape[-1])[:, None] * self.frequency * translation[None, :]
		constant = jnp.ones((1, translation.shape[0]))

		return jnp.concatenate([constant, jnp.cos(angle), jnp.sin(angle)], 0)


input_norms = ("tanh", "tanh_fixed_alpha", "tanh_learnable_alpha", "none")


@nnx.dataclass
class OrthogonalPolynomial(Basis):
	"""Chebyshev (T_k) or Legendre (P_k) series of a tanh-normalised input."""

	series_coeffs: nnx.Param
	input_scale: nnx.Param | None = nnx.data(default=None)
	num_groups: int = nnx.static(default=8)
	family: str = nnx.static(default="chebyshev")
	input_norm: str = nnx.static(default="tanh")

	@classmethod
	def create(
		cls,
		family: str = "chebyshev",
		num_groups: int = 8,
		*,
		degree: int = 5,
		input_norm: str = "tanh",
		rngs: nnx.Rngs,
	) -> Self:
		if input_norm not in input_norms:
			raise ValueError(f"unknown input_norm {input_norm!r}")

		series_coeffs = 0.1 * jax.random.normal(rngs.params(), (num_groups, degree + 1))

		input_scale = None
		if input_norm == "tanh_learnable_alpha":
			input_scale = nnx.Param(jnp.full((num_groups,), 0.5))

		return cls(nnx.Param(series_coeffs), input_scale, num_groups, family, input_norm)

	def coefficients(self, noise_key=None, batch_shape=()):
		if self.input_scale is None:
			return (self.series_coeffs[...],)

		return self.series_coeffs[...], self.input_scale[...]

	def normalise(self, x, groups, input_scale):
		if self.input_norm == "tanh":
			return jnp.tanh(x)

		if self.input_norm == "tanh_fixed_alpha":
			return jnp.tanh(0.5 * x)

		if self.input_norm == "tanh_learnable_alpha":
			return jnp.tanh(input_scale[groups] * x)

		return x

	def evaluate(self, x, series_coeffs, input_scale=None):
		groups = group_index(x.shape[-1], self.num_groups)
		z = self.normalise(x, groups, input_scale)
		series_coeffs = series_coeffs[groups]

		previous, current = jnp.ones_like(z), z
		total = series_coeffs[..., 0]
		if series_coeffs.shape[-1] > 1:
			total = total + series_coeffs[..., 1] * current

		for order in range(1, series_coeffs.shape[-1] - 1):
			if self.family == "chebyshev":
				previous, current = current, 2 * z * current - previous
			else:
				previous, current = current, ((2 * order + 1) * z * current - order * previous) / (order + 1)

			total = total + series_coeffs[..., order + 1] * current

		return total


def appell_matrix(degree, family):
	"""matrix[k, j, m] such that F^(m) / m! = sum_j (sum_k c_k matrix[k, j, m]) A_j."""
	matrix = np.zeros((degree + 1, degree + 1, degree + 1), np.float32)

	for j in range(degree + 1):
		for m in range(degree + 1 - j):
			if family == "hermite":
				matrix[j + m, j, m] = math.comb(j + m, j)
			else:
				matrix[j + m, j, m] = 1.0 / math.factorial(m)

	return jnp.asarray(matrix)


@nnx.dataclass
class AppellPolynomial(Basis):
	"""Hermite (He_k) or Taylor (x^k / k!) series: Appell sequences, so the translated
	layer factors exactly into degree + 1 terms. Starts random or fitted to an activation."""

	series_coeffs: nnx.Param
	num_groups: int = nnx.static(default=8)
	family: str = nnx.static(default="hermite")
	backend: str = nnx.static(default="auto")

	@classmethod
	def create(
		cls,
		family: str = "hermite",
		num_groups: int = 8,
		*,
		target: str = "random",
		degree: int = 5,
		backend: str = "auto",
		rngs: nnx.Rngs,
	) -> Self:
		"""target: "random" (0.1 N(0, 1)) or an activation the series is fitted to. backend: "auto"
		(follow the global setting), "cuda" or "xla"."""
		if target == "random":
			series_coeffs = 0.1 * jax.random.normal(rngs.params(), (num_groups, degree + 1))
		else:
			series_fit = jnp.asarray(fit.appell(target, family, degree), jnp.float32)
			series_coeffs = jnp.tile(series_fit, (num_groups, 1))

		return cls(nnx.Param(series_coeffs), num_groups, family, backend)

	def uses_cuda(self):
		if self.backend == "xla":
			return False

		if self.series_coeffs.shape[-1] > cuda.max_capacity:
			return False

		if self.backend == "cuda":
			return cuda.available()

		return cuda.is_kernel_enabled() and cuda.available()

	def __call__(self, x):
		if self.uses_cuda():
			return cuda.appell_value(x, self.series_coeffs[...], self.family)

		return super().__call__(x)

	def coefficients(self, noise_key=None, batch_shape=()):
		return (self.series_coeffs[...],)

	def polynomials(self, x, degree):
		if self.family == "hermite":
			values = [jnp.ones_like(x), x]
			for order in range(1, degree):
				values.append(x * values[order] - order * values[order - 1])
		else:
			values = [jnp.ones_like(x)]
			for order in range(1, degree + 1):
				values.append(values[-1] * x / order)

		return jnp.stack(values[: degree + 1], -1)

	def evaluate(self, x, series_coeffs):
		groups = group_index(x.shape[-1], self.num_groups)
		polynomials = self.polynomials(x, series_coeffs.shape[-1] - 1)

		return jnp.sum(polynomials * series_coeffs[groups], -1)

	def value_and_derivative(self, x):
		"""F and F' from one stack of polynomials. Appell sequences satisfy p_k' = k p_{k-1} for He_k
		and p_k' = p_{k-1} for x^k / k!, so F' is the same series with shifted coefficients; this
		avoids jax.jvp through the series, which keeps a second stack for the tangents. The CUDA
		kernel computes both in one pass and recomputes the polynomials in the backward pass."""
		if self.uses_cuda():
			return cuda.appell_value_and_derivative(x, self.series_coeffs[...], self.family)

		series_coeffs = self.series_coeffs[...]
		degree = series_coeffs.shape[-1] - 1
		coeffs = series_coeffs[group_index(x.shape[-1], self.num_groups)]

		derivative_coeffs = coeffs[:, 1:]
		if self.family == "hermite":
			derivative_coeffs = derivative_coeffs * jnp.arange(1, degree + 1)

		polynomials = self.polynomials(x, degree)
		value = jnp.sum(polynomials * coeffs, -1)
		derivative = jnp.sum(polynomials[..., :degree] * derivative_coeffs, -1)

		return value, derivative

	def shift_rank(self):
		return self.series_coeffs.shape[-1]

	def shift_features(self, x):
		if self.uses_cuda():
			return cuda.appell_shift_features(x, self.series_coeffs[...], self.family)

		series_coeffs = self.series_coeffs[...]
		degree = series_coeffs.shape[-1] - 1
		groups = group_index(x.shape[-1], self.num_groups)

		derivative_coeffs = jnp.einsum("gk,kjm->gjm", series_coeffs, appell_matrix(degree, self.family))

		return jnp.einsum("...pj,pjm->...mp", self.polynomials(x, degree), derivative_coeffs[groups])

	def shift_weights(self, translation):
		return translation[None, :] ** jnp.arange(self.series_coeffs.shape[-1])[:, None]


@nnx.dataclass
class Spline(Basis):
	"""A clamped cubic B-spline on a uniform grid of `grid_size` intervals over `domain`, constant
	outside it: GS-KAN's basis (Eliasson, arXiv:2512.09084), one per group. It has no exact
	translation form (Theorem: no finite factorisation), so the exact layer evaluates every edge.
	A "random" start draws the coefficients from N(0, 1)."""

	coeffs: nnx.Param
	num_groups: int = nnx.static()
	domain: tuple = nnx.static(default=(-3.0, 3.0))

	@classmethod
	def create(
		cls,
		target: str = "identity",
		num_groups: int = 8,
		*,
		grid_size: int = 8,
		domain: tuple[float, float] = (-3.0, 3.0),
		rngs: nnx.Rngs,
	) -> Self:
		domain = (float(domain[0]), float(domain[1]))

		if target == "random":
			coeffs = jax.random.normal(rngs.params(), (num_groups, grid_size + 3))
		else:
			coeffs = jnp.tile(jnp.asarray(fit.spline(target, grid_size, domain), jnp.float32), (num_groups, 1))

		return cls(nnx.Param(coeffs), num_groups, domain)

	def coefficients(self, noise_key=None, batch_shape=()):
		return (self.coeffs[...],)

	def evaluate(self, x, coeffs):
		low, high = self.domain
		grid_size = coeffs.shape[-1] - 3
		groups = group_index(x.shape[-1], self.num_groups)

		position = (jnp.clip(x, low, high) - low) / ((high - low) / grid_size)
		interval = jnp.clip(jnp.floor(position), 0, grid_size - 1)
		fraction = position - interval
		interval = interval.astype(jnp.int32)

		weights = (
			(1 - fraction) ** 3 / 6,
			(3 * fraction**3 - 6 * fraction**2 + 4) / 6,
			(-3 * fraction**3 + 3 * fraction**2 + 3 * fraction + 1) / 6,
			fraction**3 / 6,
		)

		return sum(weight * coeffs[groups, interval + offset] for offset, weight in enumerate(weights))


def create_basis(kind: str, target: str = "gelu", num_groups: int = 8, *, rngs: nnx.Rngs, **options) -> Basis:
	"""kind: "pau", "fourier", "chebyshev", "legendre", "hermite", "taylor" or "spline".
	target: "identity", "gelu", "silu" or "random"; Chebyshev and Legendre are always random."""
	if kind == "pau":
		return PAU.create(target, num_groups, rngs=rngs, **options)

	if kind == "spline":
		return Spline.create(target, num_groups, rngs=rngs, **options)

	if kind == "fourier":
		return Fourier.create(target, num_groups, rngs=rngs, **options)

	if kind in ("chebyshev", "legendre"):
		return OrthogonalPolynomial.create(kind, num_groups, rngs=rngs, **options)

	if kind in ("hermite", "taylor"):
		return AppellPolynomial.create(kind, num_groups, target=target, rngs=rngs, **options)

	raise ValueError(f"unknown basis {kind!r}")
