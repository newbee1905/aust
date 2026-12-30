"""Read and ablate the edge-dependent terms of a trained model."""

import jax.numpy as jnp
import numpy as np
from flax import nnx

from .layers import AUSTLayer, Translation


def aust_layers(model):
	return [node for _, node in nnx.iter_graph(model) if isinstance(node, AUSTLayer)]


def translations(model):
	"""The translation t of every translated layer, as numpy arrays."""
	return [np.asarray(node()) for _, node in nnx.iter_graph(model) if isinstance(node, Translation)]


def remove_translations(model):
	"""Set every translation to 0 in place; each layer then computes GR-KAN with its weights."""
	for _, node in nnx.iter_graph(model):
		if isinstance(node, Translation):
			node.raw[...] = jnp.zeros_like(node.raw[...])


def remove_derivative_terms(model):
	"""Set every free derivative weight V to 0 in place."""
	for layer in aust_layers(model):
		if layer.derivative_weight is not None:
			layer.derivative_weight[...] = jnp.zeros_like(layer.derivative_weight[...])
