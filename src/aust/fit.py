"""Least-squares fits of a basis to a target activation, cached on disk."""

import functools
import json
import os

import numpy as np
from scipy.optimize import least_squares

cache_path = os.path.join(os.path.expanduser("~"), ".cache", "aust", "fits.json")


def gelu(x):
	return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def silu(x):
	return x / (1.0 + np.exp(-x))


def identity(x):
	return x


targets = {"identity": identity, "gelu": gelu, "silu": silu, "swish": silu}


def evaluate_rational_numpy(x, numerator, denominator, version):
	"""P / Q for the PAU versions of rational_activations (Molina et al. 2020; Delfosse et al.)."""
	polynomial = np.polynomial.polynomial.polyval(x, numerator)

	if version == "A":
		safe_sum = sum(abs(coeff) * np.abs(x) ** (power + 1) for power, coeff in enumerate(denominator))

		return polynomial / (1.0 + safe_sum)

	if version in ("B", "D"):
		inner = sum(coeff * x ** (power + 1) for power, coeff in enumerate(denominator))

		return polynomial / (1.0 + np.abs(inner))

	if version == "C":
		inner = sum(coeff * x**power for power, coeff in enumerate(denominator))

		return polynomial / (0.1 + np.abs(inner))

	raise ValueError(f"unknown PAU version {version!r}")


def load_cache():
	try:
		with open(cache_path) as file:
			return json.load(file)
	except (OSError, json.JSONDecodeError):
		return {}


def store_cache(key, value):
	try:
		os.makedirs(os.path.dirname(cache_path), exist_ok=True)

		cache = load_cache()
		cache[key] = value

		staging_path = f"{cache_path}.{os.getpid()}.tmp"
		with open(staging_path, "w") as file:
			json.dump(cache, file)

		os.replace(staging_path, cache_path)
	except OSError:
		pass


def rational_identity(num_numerator_coeffs, num_denominator_coeffs, version):
	numerator = np.zeros(num_numerator_coeffs)
	numerator[1] = 1.0

	denominator = np.zeros(num_denominator_coeffs)
	if version == "C":
		denominator[0] = 0.9

	return numerator, denominator


@functools.cache
def rational(target, num_numerator_coeffs=6, num_denominator_coeffs=4, version="A", domain=(-3.0, 3.0)):
	"""(numerator, denominator) of a PAU fitted to `target` on `domain`."""
	if target == "identity":
		numerator, denominator = rational_identity(num_numerator_coeffs, num_denominator_coeffs, version)

		return tuple(numerator), tuple(denominator)

	key = f"rational/{target}/{num_numerator_coeffs}/{num_denominator_coeffs}/{version}/{domain[0]}/{domain[1]}"
	cached = load_cache().get(key)
	if cached is not None:
		return tuple(cached[0]), tuple(cached[1])

	x = np.linspace(*domain, 4001)
	y = targets[target](x)
	start = np.concatenate(rational_identity(num_numerator_coeffs, num_denominator_coeffs, version))

	def residual(params):
		numerator = params[:num_numerator_coeffs]
		denominator = params[num_numerator_coeffs:]

		return evaluate_rational_numpy(x, numerator, denominator, version) - y

	result = least_squares(residual, start, method="lm", max_nfev=20000)
	numerator = result.x[:num_numerator_coeffs].tolist()
	denominator = result.x[num_numerator_coeffs:].tolist()

	store_cache(key, [numerator, denominator])

	return tuple(numerator), tuple(denominator)


@functools.cache
def fourier(target, num_harmonics=5, frequency=np.pi / 4):
	"""(cos_coeffs, sin_coeffs) fitted to `target` over one period, weighted by the
	N(0, 1) density plus a floor of 1e-3."""
	x = np.linspace(-np.pi / frequency, np.pi / frequency, 4001)
	harmonics = np.arange(1, num_harmonics + 1)

	constant = np.ones((len(x), 1))
	cosines = np.cos(np.outer(x, harmonics) * frequency)
	sines = np.sin(np.outer(x, harmonics) * frequency)
	design = np.concatenate([constant, cosines, sines], axis=1)

	weights = np.sqrt(np.exp(-0.5 * x**2) + 1e-3)
	solution, *_ = np.linalg.lstsq(design * weights[:, None], targets[target](x) * weights, rcond=None)

	return tuple(solution[: num_harmonics + 1]), tuple(solution[num_harmonics + 1 :])


def spline_design(x, grid_size, domain):
	"""The grid_size + 3 uniform cubic B-splines on `domain` at x, clamped: x outside the domain
	is moved to its nearest end, so the spline is constant there."""
	low, high = domain
	position = (np.clip(x, low, high) - low) / ((high - low) / grid_size)
	interval = np.clip(np.floor(position), 0, grid_size - 1).astype(int)
	fraction = position - interval

	weights = np.stack(
		[
			(1 - fraction) ** 3 / 6,
			(3 * fraction**3 - 6 * fraction**2 + 4) / 6,
			(-3 * fraction**3 + 3 * fraction**2 + 3 * fraction + 1) / 6,
			fraction**3 / 6,
		],
		-1,
	)

	design = np.zeros((len(x), grid_size + 3))
	for offset in range(4):
		design[np.arange(len(x)), interval + offset] = weights[:, offset]

	return design


@functools.cache
def spline(target, grid_size=8, domain=(-3.0, 3.0)):
	"""Clamped cubic B-spline coefficients fitted to `target` on `domain`, weighted by the
	N(0, 1) density plus a floor of 1e-3."""
	x = np.linspace(*domain, 4001)
	weights = np.sqrt(np.exp(-0.5 * x**2) + 1e-3)
	design = spline_design(x, grid_size, domain)

	solution, *_ = np.linalg.lstsq(design * weights[:, None], targets[target](x) * weights, rcond=None)

	return tuple(solution)


def appell_polynomials(x, degree, family):
	"""He_0..He_degree (probabilists' Hermite) or x^k / k!, stacked on the last axis."""
	if family == "hermite":
		values = [np.ones_like(x), x]
		for order in range(1, degree):
			values.append(x * values[order] - order * values[order - 1])
	else:
		values = [np.ones_like(x)]
		for order in range(1, degree + 1):
			values.append(values[-1] * x / order)

	return np.stack(values[: degree + 1], -1)


def appell(target, family="hermite", degree=5):
	"""Series coefficients fitted to `target` on [-4, 4], weighted as in `fourier`."""
	x = np.linspace(-4.0, 4.0, 4001)
	design = appell_polynomials(x, degree, family)

	weights = np.sqrt(np.exp(-0.5 * x**2) + 1e-3)
	solution, *_ = np.linalg.lstsq(design * weights[:, None], targets[target](x) * weights, rcond=None)

	return tuple(solution)
