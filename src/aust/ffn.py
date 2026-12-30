"""Feed-forward blocks over a list of widths, e.g. [hidden_size, 4 * hidden_size, hidden_size]:

mlp      Linear, activation, Linear.
kan      AUSTLayers; `basis_targets` sets the start of each layer's basis. KAT's scheme
         is ("identity", "silu").
fourier_kan  FourierKANLayers: a Fourier series on every edge (GistNoesis FourierKAN).
mlp_pau  Linear, grouped PAU, Linear: an MLP with a learnable activation (Molina et al. 2020).
gr_pau   grouped activations without weights (all widths equal).
"""

from collections.abc import Sequence
from typing import Self

import jax
import jax.numpy as jnp
from flax import nnx

from .bases import create_basis, gain_sample
from .layers import AUSTLayer, FourierKANLayer, GroupActivation, matmul

activations = {"gelu": jax.nn.gelu, "silu": jax.nn.silu}


@nnx.dataclass
class MLP(nnx.Module):
	"""Linear layers with an activation between them. The activations run in float32; with a
	compute_dtype ("bfloat16") only the matrix products use it, accumulating in float32."""

	layers: list = nnx.data()
	activation: str = nnx.static(default="gelu")
	compute_dtype: str | None = nnx.static(default=None)

	@classmethod
	def create(
		cls,
		widths: Sequence[int],
		activation: str = "gelu",
		*,
		weight_init: str = "default",
		compute_dtype: str | None = None,
		rngs: nnx.Rngs,
	) -> Self:
		"""weight_init: "default" (Flax's truncated LeCun normal) or "variance_preserving", which
		draws layer i from N(0, gain / d_in) with gain 1 for the first layer and 1 / E[a(x)^2],
		x ~ N(0, 1), after the activation a: the gain GR-KAN gives its weights, and the one KAT's
		code intends for fc2."""
		layers = [nnx.Linear(in_width, out_width, rngs=rngs) for in_width, out_width in pairs(widths)]

		if weight_init == "variance_preserving":
			activation_gain = 1.0 / float(jnp.mean(activations[activation](gain_sample) ** 2))

			for index, layer in enumerate(layers):
				in_width, out_width = layer.kernel.shape
				gain = 1.0 if index == 0 else activation_gain
				layer.kernel[...] = jax.random.normal(rngs.params(), (in_width, out_width)) * jnp.sqrt(gain / in_width)
		elif weight_init != "default":
			raise ValueError(f"unknown MLP weight_init {weight_init!r}")

		return cls(layers, activation, compute_dtype)

	def linear(self, layer, x):
		output = matmul(x, layer.kernel[...], self.compute_dtype)

		return output + layer.bias[...] if layer.bias is not None else output

	def __call__(self, x: jax.Array) -> jax.Array:
		x = x.astype(jnp.float32)

		for layer in self.layers[:-1]:
			x = activations[self.activation](self.linear(layer, x))

		return self.linear(self.layers[-1], x)


@nnx.dataclass
class Sequential(nnx.Module):
	layers: list = nnx.data()

	def __call__(self, x: jax.Array) -> jax.Array:
		for layer in self.layers:
			x = layer(x)

		return x


def pairs(widths):
	return list(zip(widths[:-1], widths[1:], strict=True))


def per_layer(basis_targets, num_layers):
	if isinstance(basis_targets, str):
		return (basis_targets,) * num_layers

	if len(basis_targets) != num_layers:
		raise ValueError(f"expected {num_layers} basis targets, got {basis_targets}")

	return tuple(basis_targets)


def kan(
	widths: Sequence[int],
	*,
	basis: str = "pau",
	basis_targets: str | Sequence[str] = "gelu",
	num_groups: int = 8,
	basis_options: dict | None = None,
	shift: str = "none",
	weight_init: str = "variance_preserving",
	translation_init: str = "zero",
	translation_variance_share: float | None = None,
	use_bias: bool = False,
	compute_dtype: str | None = None,
	rngs: nnx.Rngs,
	**layer_options,
) -> Sequential:
	"""Build one grouped AUSTLayer per adjacent pair of widths. Each input width must divide evenly into groups."""
	targets = per_layer(basis_targets, len(widths) - 1)

	layers = []
	for (in_width, out_width), target in zip(pairs(widths), targets, strict=True):
		layer_basis = create_basis(basis, target, num_groups, rngs=rngs, **(basis_options or {}))

		# A layer that starts as the identity has kappa(F) = 0: its translations add only a bias, and
		# the centred Sprecher rule, which targets the share outside GR-KAN, has nothing to target.
		# Such a layer starts untranslated.
		layer_translation_init = translation_init
		if translation_init == "sprecher_centred" and target == "identity":
			layer_translation_init = "zero"

		layer = AUSTLayer.create(
			in_width,
			out_width,
			layer_basis,
			shift=shift,
			weight_init=weight_init,
			translation_init=layer_translation_init,
			translation_variance_share=translation_variance_share,
			use_bias=use_bias,
			compute_dtype=compute_dtype,
			rngs=rngs,
			**layer_options,
		)
		layers.append(layer)

	return Sequential(layers)


def fourier_kan(widths: Sequence[int], *, num_harmonics: int = 5, rngs: nnx.Rngs) -> Sequential:
	layers = [
		FourierKANLayer.create(in_width, out_width, num_harmonics=num_harmonics, rngs=rngs)
		for in_width, out_width in pairs(widths)
	]

	return Sequential(layers)


def mlp_pau(
	widths: Sequence[int],
	*,
	basis_targets: str | Sequence[str] = "gelu",
	num_groups: int = 8,
	basis_options: dict | None = None,
	weight_init: str = "variance_preserving",
	rngs: nnx.Rngs,
) -> Sequential:
	targets = per_layer(basis_targets, len(widths) - 2)

	layers = [nnx.Linear(widths[0], widths[1], rngs=rngs)]
	for (in_width, out_width), target in zip(pairs(widths[1:]), targets, strict=True):
		layer_basis = create_basis("pau", target, num_groups, rngs=rngs, **(basis_options or {}))

		layer = AUSTLayer.create(in_width, out_width, layer_basis, weight_init=weight_init, use_bias=True, rngs=rngs)
		layers.append(layer)

	return Sequential(layers)


def gr_pau(
	width: int,
	num_layers: int = 2,
	*,
	basis_targets: str | Sequence[str] = "gelu",
	num_groups: int = 8,
	basis_options: dict | None = None,
	rngs: nnx.Rngs,
) -> Sequential:
	layers = []
	for target in per_layer(basis_targets, num_layers):
		layer_basis = create_basis("pau", target, num_groups, rngs=rngs, **(basis_options or {}))
		layers.append(GroupActivation(layer_basis))

	return Sequential(layers)


def feedforward(kind: str, widths: Sequence[int], *, rngs: nnx.Rngs, **options) -> MLP | Sequential:
	"""kind: "mlp" (option: activation), "kan", "fourier_kan", "mlp_pau" or "gr_pau"."""
	if kind == "mlp":
		return MLP.create(widths, rngs=rngs, **options)

	if kind == "kan":
		return kan(widths, rngs=rngs, **options)

	if kind == "fourier_kan":
		return fourier_kan(widths, rngs=rngs, **options)

	if kind == "mlp_pau":
		return mlp_pau(widths, rngs=rngs, **options)

	if kind == "gr_pau":
		if len(set(widths)) != 1:
			raise ValueError("gr_pau keeps the width, so all widths must be equal")

		return gr_pau(widths[0], len(widths) - 1, rngs=rngs, **options)

	raise ValueError(f"unknown feed-forward kind {kind!r}")
