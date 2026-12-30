from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import jax.numpy as jnp
from flax import nnx

import aust


def test_distribution():
	assert aust.__version__ == version("aust")
	package = files(aust)
	assert package.joinpath("py.typed").is_file()
	for name in ("common.cuh", "rational.cu", "fourier.cu", "appell.cu"):
		assert package.joinpath("kernels", name).is_file()


def test_quick_start():
	readme = Path(__file__).parents[1] / "README.md"
	code = readme.read_text(encoding="utf-8").split("```python\n", 1)[1].split("```", 1)[0]
	exec(compile(code, str(readme), "exec"), {})


def test_sequence_mixed_precision():
	model = aust.kan([8, 16, 3], compute_dtype="bfloat16", rngs=nnx.Rngs(0))
	output = model(jnp.ones((2, 4, 8), dtype=jnp.bfloat16))
	assert output.shape == (2, 4, 3)
	assert output.dtype == jnp.float32
