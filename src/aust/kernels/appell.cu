// Appell bases per group: F(x) = sum_{k=0}^{G} c_k p_k(x) with an Appell sequence p_k,
// p_k' = kappa_k p_{k-1}:
//   Hermite (family 0)  probabilists' He_k, p_{k+1} = x p_k - k p_{k-1}, kappa_k = k
//   Taylor  (family 1)  x^k / k!,           p_{k+1} = x p_k / (k + 1),   kappa_k = 1
// Three outputs, each with a tiled backward pass:
//   value                 F
//   value_and_derivative  F and F' = sum_k c_k kappa_k p_{k-1}
//   shift_features        S_m = F^(m) / m! = sum_{k >= m} c_k w(k, m) p_{k-m}, m = 0..G, stored
//                         (..., G + 1, features), with w(k, m) = binom(k, m) for Hermite and 1 / m!
//                         for Taylor; with them F(x + t) = sum_m t^m S_m(x) (HAUST-exact)
// The backward pass recomputes the polynomials instead of storing them, which is what the XLA
// path cannot avoid and why its Hermite layers need several micro-batches.
// The coefficients of a thread's group live in registers, zero-padded to the capacity; every loop
// stops at the degree, so the padded polynomials are never evaluated.
#include "common.cuh"

enum AppellOutput {
	output_value = 0,
	output_value_and_derivative = 1,
	output_shift_features = 2
};

enum AppellFamily {
	hermite_family = 0,
	taylor_family = 1
};

template <int capacity>
__device__ __forceinline__ void load_appell(
	const float* __restrict__ coeffs,
	int group,
	int count,
	float (&c)[capacity]
) {
#pragma unroll
	for (int k = 0; k < capacity; ++k) {
		c[k] = k < count ? coeffs[group * count + k] : 0.0f;
	}
}

// p_0..p_{count-1} at x; entries at or above count are left at zero.
template <int capacity>
__device__ __forceinline__ void appell_polynomials(float x, int count, int family, float (&p)[capacity]) {
	p[0] = 1.0f;

#pragma unroll
	for (int k = 1; k < capacity; ++k) {
		p[k] = 0.0f;
	}

	if (count > 1) {
		p[1] = x;
	}

#pragma unroll
	for (int k = 1; k + 1 < capacity; ++k) {
		if (k + 1 < count) {
			p[k + 1] = family == hermite_family ? fmaf(x, p[k], -(float)k * p[k - 1]) : p[k] * x / (float)(k + 1);
		}
	}
}

__device__ __forceinline__ float appell_kappa(int k, int family) {
	return family == hermite_family ? (float)k : 1.0f;
}

// S_m(x) = sum_{k >= m} c_k w(k, m) p_{k-m}, the m-th shift feature.
template <int capacity>
__device__ __forceinline__ float appell_shift_feature(
	const float (&c)[capacity],
	const float (&p)[capacity],
	int m,
	int count,
	int family
) {
	float inverse_factorial = 1.0f;

	for (int i = 2; i <= m; ++i) {
		inverse_factorial /= (float)i;
	}

	float sum = 0.0f;
	float binomial = 1.0f;  // binom(k, m) for k = m

	for (int k = m; k < count; ++k) {
		float weight = family == hermite_family ? binomial : inverse_factorial;
		sum = fmaf(c[k] * weight, p[k - m], sum);
		binomial = binomial * (float)(k + 1) / (float)(k + 1 - m);
	}

	return sum;
}

template <int capacity, int output>
__global__ void appell_forward_kernel(
	const float* __restrict__ x,
	const float* __restrict__ coeffs,
	float* __restrict__ first,
	float* __restrict__ second,
	int64_t rows,
	int features,
	int group_size,
	int count,
	int family
) {
	int feature = blockIdx.x * blockDim.x + threadIdx.x;

	if (feature >= features) {
		return;
	}

	float c[capacity];
	load_appell<capacity>(coeffs, feature / group_size, count, c);

	int64_t row_stride = (int64_t)gridDim.y * blockDim.y;

	for (int64_t row = blockIdx.y * blockDim.y + threadIdx.y; row < rows; row += row_stride) {
		int64_t index = row * features + feature;

		float p[capacity];
		appell_polynomials<capacity>(x[index], count, family, p);

		if (output == output_shift_features) {
			for (int m = 0; m < count; ++m) {
				first[(row * count + m) * features + feature] =
					appell_shift_feature<capacity>(c, p, m, count, family);
			}

			continue;
		}

		float value = 0.0f;
		float derivative = 0.0f;

#pragma unroll
		for (int k = 0; k < capacity; ++k) {
			if (k < count) {
				value = fmaf(c[k], p[k], value);

				if (output == output_value_and_derivative && k >= 1) {
					derivative = fmaf(c[k] * appell_kappa(k, family), p[k - 1], derivative);
				}
			}
		}

		first[index] = value;

		if (output == output_value_and_derivative) {
			second[index] = derivative;
		}
	}
}

template <int capacity, int output>
__global__ void appell_backward_kernel(
	const float* __restrict__ grad_first,
	const float* __restrict__ grad_second,
	const float* __restrict__ x,
	const float* __restrict__ coeffs,
	float* __restrict__ grad_x,
	float* __restrict__ grad_coeffs,
	int64_t rows,
	int features,
	int group_size,
	int64_t rows_per_block,
	int count,
	int family
) {
	int group = blockIdx.y;

	float c[capacity];
	load_appell<capacity>(coeffs, group, count, c);

	float local[capacity] = {};

	int64_t first_row = (int64_t)blockIdx.x * rows_per_block;
	int64_t last_row = min(first_row + rows_per_block, rows);

	for (int column = threadIdx.x; column < group_size; column += blockDim.x) {
		int feature = group * group_size + column;

		for (int64_t row = first_row + threadIdx.y; row < last_row; row += blockDim.y) {
			int64_t index = row * features + feature;

			float p[capacity];
			appell_polynomials<capacity>(x[index], count, family, p);

			float g_x = 0.0f;

			if (output == output_shift_features) {
				// dS_m/dc_k = w(k, m) p_{k-m}; dS_m/dx = (m + 1) S_{m+1}.
				for (int m = 0; m < count; ++m) {
					float g_m = grad_first[(row * count + m) * features + feature];

					if (m + 1 < count) {
						g_x = fmaf(g_m * (float)(m + 1), appell_shift_feature<capacity>(c, p, m + 1, count, family), g_x);
					}

					float inverse_factorial = 1.0f;
					for (int i = 2; i <= m; ++i) {
						inverse_factorial /= (float)i;
					}

					float binomial = 1.0f;

#pragma unroll
					for (int k = 0; k < capacity; ++k) {
						if (k >= m && k < count) {
							float weight = family == hermite_family ? binomial : inverse_factorial;
							local[k] = fmaf(g_m * weight, p[k - m], local[k]);
							binomial = binomial * (float)(k + 1) / (float)(k + 1 - m);
						}
					}
				}
			} else {
				float g_value = grad_first[index];
				float g_derivative = output == output_value_and_derivative ? grad_second[index] : 0.0f;

				float derivative = 0.0f;
				float second_derivative = 0.0f;

#pragma unroll
				for (int k = 0; k < capacity; ++k) {
					if (k < count) {
						float update = g_value * p[k];

						if (k >= 1) {
							float kappa = appell_kappa(k, family);
							derivative = fmaf(c[k] * kappa, p[k - 1], derivative);

							if (output == output_value_and_derivative) {
								update = fmaf(g_derivative * kappa, p[k - 1], update);
							}

							if (output == output_value_and_derivative && k >= 2) {
								second_derivative =
									fmaf(c[k] * kappa * appell_kappa(k - 1, family), p[k - 2], second_derivative);
							}
						}

						local[k] += update;
					}
				}

				g_x = g_value * derivative;

				if (output == output_value_and_derivative) {
					g_x = fmaf(g_derivative, second_derivative, g_x);
				}
			}

			grad_x[index] = g_x;
		}
	}

	block_reduce_store(local, count, grad_coeffs + group * count);
}

struct AppellShape {
	int64_t rows;
	int features;
	int groups;
	int count;
};

ffi::Error appell_shape(ffi::Buffer<ffi::F32>& x, ffi::Buffer<ffi::F32>& coeffs, AppellShape& shape) {
	ffi::Error error = check_group_shapes(x.dimensions(), coeffs.dimensions(), coeffs.dimensions());

	if (error.failure()) {
		return error;
	}

	shape.features = (int)last_dimension(x.dimensions());
	shape.rows = x.element_count() / shape.features;
	shape.groups = (int)coeffs.dimensions()[0];
	shape.count = (int)coeffs.dimensions()[1];

	if (shape.count < 1 || shape.count > max_capacity) {
		return ffi::Error::InvalidArgument("expected coefficients (groups, degree + 1), degree + 1 <= 32");
	}

	return ffi::Error::Success();
}

template <int output>
ffi::Error appell_forward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	int family,
	float* first,
	float* second
) {
	AppellShape shape;
	ffi::Error error = appell_shape(x, coeffs, shape);

	if (error.failure() || shape.rows == 0) {
		return error;
	}

	ForwardLaunch launch = forward_launch(shape.rows, shape.features);

	dispatch_capacity(shape.count, [&](auto capacity) {
		appell_forward_kernel<capacity.value, output><<<launch.grid, launch.block, 0, stream>>>(
			x.typed_data(),
			coeffs.typed_data(),
			first,
			second,
			shape.rows,
			shape.features,
			shape.features / shape.groups,
			shape.count,
			family
		);
	});

	return ffi::Error::Success();
}

template <int output>
ffi::Error appell_backward(
	cudaStream_t stream,
	const float* grad_first,
	const float* grad_second,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	int family,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_coeffs
) {
	AppellShape shape;
	ffi::Error error = appell_shape(x, coeffs, shape);

	if (error.failure()) {
		return error;
	}

	if (shape.rows == 0) {
		cudaMemsetAsync(grad_coeffs->typed_data(), 0, coeffs.element_count() * sizeof(float), stream);

		return ffi::Error::Success();
	}

	int group_size = shape.features / shape.groups;
	BackwardLaunch launch = backward_launch(shape.rows, shape.groups, group_size);
	PartialSums partials(stream, launch.grid.x, coeffs.element_count());

	dispatch_capacity(shape.count, [&](auto capacity) {
		appell_backward_kernel<capacity.value, output><<<launch.grid, launch.block, 0, stream>>>(
			grad_first,
			grad_second,
			x.typed_data(),
			coeffs.typed_data(),
			grad_x->typed_data(),
			partials.data,
			shape.rows,
			shape.features,
			group_size,
			launch.rows_per_block,
			shape.count,
			family
		);
	});

	partials.reduce_into(grad_coeffs->typed_data());

	return ffi::Error::Success();
}

ffi::Error appell_value(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> value,
	int32_t family
) {
	return appell_forward<output_value>(stream, x, coeffs, family, value->typed_data(), nullptr);
}

ffi::Error appell_value_and_derivative(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> value,
	ffi::ResultBuffer<ffi::F32> derivative,
	int32_t family
) {
	return appell_forward<output_value_and_derivative>(
		stream,
		x,
		coeffs,
		family,
		value->typed_data(),
		derivative->typed_data()
	);
}

ffi::Error appell_shift_features_forward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> output,
	int32_t family
) {
	return appell_forward<output_shift_features>(stream, x, coeffs, family, output->typed_data(), nullptr);
}

ffi::Error appell_value_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_coeffs,
	int32_t family
) {
	return appell_backward<output_value>(
		stream,
		grad_value.typed_data(),
		nullptr,
		x,
		coeffs,
		family,
		grad_x,
		grad_coeffs
	);
}

ffi::Error appell_value_and_derivative_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> grad_derivative,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_coeffs,
	int32_t family
) {
	return appell_backward<output_value_and_derivative>(
		stream,
		grad_value.typed_data(),
		grad_derivative.typed_data(),
		x,
		coeffs,
		family,
		grad_x,
		grad_coeffs
	);
}

ffi::Error appell_shift_features_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_features,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_coeffs,
	int32_t family
) {
	return appell_backward<output_shift_features>(
		stream,
		grad_features.typed_data(),
		nullptr,
		x,
		coeffs,
		family,
		grad_x,
		grad_coeffs
	);
}

// clang-format off
using AppellStream = ffi::PlatformStream<cudaStream_t>;
using AppellInput = ffi::Buffer<ffi::F32>;
using AppellOutputBuffer = ffi::Buffer<ffi::F32>;

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellValue,
	appell_value,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellValueAndDerivative,
	appell_value_and_derivative,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellShiftFeatures,
	appell_shift_features_forward,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellValueBackward,
	appell_value_backward,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellValueAndDerivativeBackward,
	appell_value_and_derivative_backward,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	AppellShiftFeaturesBackward,
	appell_shift_features_backward,
	ffi::Ffi::Bind()
		.Ctx<AppellStream>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Arg<AppellInput>()
		.Ret<AppellOutputBuffer>()
		.Ret<AppellOutputBuffer>()
		.Attr<int32_t>("family")
);
// clang-format on
