"""AUST: KAN layers with group-shared bases and Sprecher translations, in JAX / Flax NNX."""

from . import bases, cuda, ffn, inspect
from .bases import PAU, AppellPolynomial, Fourier, OrthogonalPolynomial, Spline, create_basis
from .cuda import get_backend, set_backend
from .ffn import MLP, Sequential, feedforward, fourier_kan, gr_pau, kan, mlp_pau
from .layers import AUSTLayer, FourierKANLayer, GroupActivation, Translation

__version__ = "0.1.0"

__all__ = [
	"PAU",
	"MLP",
	"AUSTLayer",
	"AppellPolynomial",
	"Fourier",
	"Spline",
	"FourierKANLayer",
	"GroupActivation",
	"OrthogonalPolynomial",
	"Sequential",
	"Translation",
	"bases",
	"create_basis",
	"cuda",
	"feedforward",
	"ffn",
	"fourier_kan",
	"get_backend",
	"gr_pau",
	"inspect",
	"kan",
	"mlp_pau",
	"set_backend",
]
