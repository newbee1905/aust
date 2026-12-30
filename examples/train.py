"""Fit y = sin(x) with a small translated KAN on CPU or GPU."""

import jax.numpy as jnp
import optax
from flax import nnx

import aust


@nnx.jit
def train_step(model, optimizer, x, y):
	loss, grads = nnx.value_and_grad(lambda net: jnp.mean((net(x) - y) ** 2))(model)
	optimizer.update(model, grads)
	return loss


def main():
	x = jnp.linspace(-2, 2, 128)[:, None]
	y = jnp.sin(x)
	model = aust.kan([1, 16, 1], num_groups=1, basis="fourier", shift="exact", rngs=nnx.Rngs(0))
	optimizer = nnx.Optimizer(model, optax.adam(0.01), wrt=nnx.Param)

	for step in range(101):
		loss = train_step(model, optimizer, x, y)
		if step % 25 == 0:
			print(f"step {step:3d}  train MSE {float(loss):.6f}")

	model.eval()
	print("Prediction at x = 1:", float(model(jnp.ones((1, 1)))[0, 0]))


if __name__ == "__main__":
	main()
