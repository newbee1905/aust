// Fourier basis per group (FourierKAN, GistNoesis; FR-KAN, Al Imran and Ishmam 2024):
//   F(x) = a_0 + sum_{k=1}^{K} a_k cos(k w x) + b_k sin(k w x) = a_0 + Re sum_k c_k z^k,
// with c_k = a_k - i b_k and z = exp(i w x). Three outputs, each with a tiled backward pass:
//   value                 F, by complex Horner (4 FMA per harmonic)
//   value_and_derivative  F and F' = -w Im sum_k k c_k z^k, by Horner with its derivative
//   shift_features        [a_0, F_k, G_k], F_k = a_k cos + b_k sin, G_k = b_k cos - a_k sin, stored
//                         (..., 2K + 1, features) so the stores coalesce; with them
//                         F(x + t) = a_0 + sum_k cos(k w t) F_k(x) + sin(k w t) G_k(x) (FAUST)
// The coefficients of a thread's group live in registers, zero-padded to the capacity.
#include "common.cuh"

enum FourierOutput {
	value_only = 0,
	value_and_derivative = 1,
	shift_features = 2
};

template <int harmonic_capacity>
struct FourierCoefficients {
	float cos_part[harmonic_capacity + 1];
	float sin_part[harmonic_capacity + 1];
};

template <int harmonic_capacity>
__device__ __forceinline__ auto load_fourier(
	const float* __restrict__ cos_coeffs,
	const float* __restrict__ sin_coeffs,
	int group,
	int harmonics
) {
	FourierCoefficients<harmonic_capacity> coefficients;
	coefficients.sin_part[0] = 0.0f;

#pragma unroll
	for (int k = 0; k <= harmonic_capacity; ++k) {
		coefficients.cos_part[k] = k <= harmonics ? cos_coeffs[group * (harmonics + 1) + k] : 0.0f;

		if (k > 0) {
			coefficients.sin_part[k] =
				k <= harmonics ? sin_coeffs[group * harmonics + k - 1] : 0.0f;
		}
	}

	return coefficients;
}

struct Complex {
	float real;
	float imaginary;
};

// a * z + c for complex a, z and c = (c_real, c_imaginary).
__device__ __forceinline__ Complex
multiply_add(Complex a, Complex z, float c_real, float c_imaginary) {
	Complex result;
	result.real = fmaf(a.real, z.real, fmaf(-a.imaginary, z.imaginary, c_real));
	result.imaginary = fmaf(a.real, z.imaginary, fmaf(a.imaginary, z.real, c_imaginary));

	return result;
}

template <int harmonic_capacity, int output>
__global__ void fourier_forward_kernel(
	const float* __restrict__ x,
	const float* __restrict__ cos_coeffs,
	const float* __restrict__ sin_coeffs,
	float* __restrict__ first,
	float* __restrict__ second,
	int64_t rows,
	int features,
	int group_size,
	int harmonics,
	float frequency
) {
	int feature = blockIdx.x * blockDim.x + threadIdx.x;

	if (feature >= features) {
		return;
	}

	auto coefficients =
		load_fourier<harmonic_capacity>(cos_coeffs, sin_coeffs, feature / group_size, harmonics);

	int width = 2 * harmonics + 1;
	int64_t row_stride = (int64_t)gridDim.y * blockDim.y;

	for (int64_t row = blockIdx.y * blockDim.y + threadIdx.y; row < rows; row += row_stride) {
		int64_t index = row * features + feature;

		Complex z;
		sincosf(frequency * x[index], &z.imaginary, &z.real);

		if (output == shift_features) {
			float cos_k = z.real;
			float sin_k = z.imaginary;

			first[row * width * features + feature] = coefficients.cos_part[0];

#pragma unroll
			for (int k = 1; k <= harmonic_capacity; ++k) {
				if (k <= harmonics) {
					float a = coefficients.cos_part[k];
					float b = coefficients.sin_part[k];

					first[(row * width + k) * features + feature] = a * cos_k + b * sin_k;
					first[(row * width + harmonics + k) * features + feature] =
						b * cos_k - a * sin_k;
				}

				float next_cos = cos_k * z.real - sin_k * z.imaginary;
				sin_k = sin_k * z.real + cos_k * z.imaginary;
				cos_k = next_cos;
			}

			continue;
		}

		Complex sum = {0.0f, 0.0f};
		Complex slope = {0.0f, 0.0f};

#pragma unroll
		for (int k = harmonic_capacity; k >= 1; --k) {
			if (k > harmonics) {
				continue;
			}

			if (output == value_and_derivative) {
				slope = multiply_add(slope, z, sum.real, sum.imaginary);
			}

			sum = multiply_add(sum, z, coefficients.cos_part[k], -coefficients.sin_part[k]);
		}

		Complex series = multiply_add(sum, z, 0.0f, 0.0f);

		first[index] = coefficients.cos_part[0] + series.real;

		if (output == value_and_derivative) {
			Complex weighted =
				multiply_add(multiply_add(slope, z, 0.0f, 0.0f), z, series.real, series.imaginary);

			second[index] = -frequency * weighted.imaginary;
		}
	}
}

template <int harmonic_capacity, int output>
__global__ void fourier_backward_kernel(
	const float* __restrict__ grad_first,
	const float* __restrict__ grad_second,
	const float* __restrict__ x,
	const float* __restrict__ cos_coeffs,
	const float* __restrict__ sin_coeffs,
	float* __restrict__ grad_x,
	float* __restrict__ grad_cos,
	float* __restrict__ grad_sin,
	int64_t rows,
	int features,
	int group_size,
	int64_t rows_per_block,
	int harmonics,
	float frequency
) {
	int group = blockIdx.y;
	auto coefficients = load_fourier<harmonic_capacity>(cos_coeffs, sin_coeffs, group, harmonics);

	float local_cos[harmonic_capacity + 1] = {};
	float local_sin[harmonic_capacity] = {};

	int width = 2 * harmonics + 1;
	int64_t first_row = (int64_t)blockIdx.x * rows_per_block;
	int64_t last_row = min(first_row + rows_per_block, rows);

	for (int column = threadIdx.x; column < group_size; column += blockDim.x) {
		int feature = group * group_size + column;

		for (int64_t row = first_row + threadIdx.y; row < last_row; row += blockDim.y) {
			int64_t index = row * features + feature;

			float sin_one;
			float cos_one;
			sincosf(frequency * x[index], &sin_one, &cos_one);

			float cos_k = cos_one;
			float sin_k = sin_one;

			float g_value = grad_first[index];
			float g_derivative = 0.0f;

			if (output == shift_features) {
				g_value = grad_first[row * width * features + feature];
			}

			if (output == value_and_derivative) {
				g_derivative = grad_second[index];
			}

			local_cos[0] += g_value;
			float g_x = 0.0f;

#pragma unroll
			for (int k = 1; k <= harmonic_capacity; ++k) {
				if (k <= harmonics) {
					float a = coefficients.cos_part[k];
					float b = coefficients.sin_part[k];
					float angular = k * frequency;

					float even = a * cos_k + b * sin_k;
					float odd = b * cos_k - a * sin_k;

					if (output == shift_features) {
						float g_even = grad_first[(row * width + k) * features + feature];
						float g_odd =
							grad_first[(row * width + harmonics + k) * features + feature];

						local_cos[k] += g_even * cos_k - g_odd * sin_k;
						local_sin[k - 1] += g_even * sin_k + g_odd * cos_k;
						g_x += angular * (g_even * odd - g_odd * even);
					} else {
						local_cos[k] += g_value * cos_k - g_derivative * angular * sin_k;
						local_sin[k - 1] += g_value * sin_k + g_derivative * angular * cos_k;
						g_x += g_value * angular * odd - g_derivative * angular * angular * even;
					}
				}

				float next_cos = cos_k * cos_one - sin_k * sin_one;
				sin_k = sin_k * cos_one + cos_k * sin_one;
				cos_k = next_cos;
			}

			grad_x[index] = g_x;
		}
	}

	block_reduce_store(local_cos, harmonics + 1, grad_cos + group * (harmonics + 1));
	block_reduce_store(local_sin, harmonics, grad_sin + group * harmonics);
}

struct FourierShape {
	int64_t rows;
	int features;
	int groups;
	int harmonics;
};

ffi::Error fourier_shape(
	ffi::Buffer<ffi::F32>& x,
	ffi::Buffer<ffi::F32>& cos_coeffs,
	ffi::Buffer<ffi::F32>& sin_coeffs,
	FourierShape& shape
) {
	ffi::Error error =
		check_group_shapes(x.dimensions(), cos_coeffs.dimensions(), sin_coeffs.dimensions());

	if (error.failure()) {
		return error;
	}

	shape.features = (int)last_dimension(x.dimensions());
	shape.rows = x.element_count() / shape.features;
	shape.groups = (int)cos_coeffs.dimensions()[0];
	shape.harmonics = (int)sin_coeffs.dimensions()[1];

	bool valid_harmonics = shape.harmonics >= 1 && shape.harmonics <= max_capacity;

	if (!valid_harmonics || cos_coeffs.dimensions()[1] != shape.harmonics + 1) {
		return ffi::Error::InvalidArgument(
			"expected cos (groups, K + 1) and sin (groups, K), 1 <= K <= 32"
		);
	}

	return ffi::Error::Success();
}

template <int output>
ffi::Error fourier_forward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	float frequency,
	float* first,
	float* second
) {
	FourierShape shape;
	ffi::Error error = fourier_shape(x, cos_coeffs, sin_coeffs, shape);

	if (error.failure() || shape.rows == 0) {
		return error;
	}

	ForwardLaunch launch = forward_launch(shape.rows, shape.features);

	dispatch_capacity(shape.harmonics, [&](auto harmonic_capacity) {
		fourier_forward_kernel<harmonic_capacity.value, output>
			<<<launch.grid, launch.block, 0, stream>>>(
				x.typed_data(),
				cos_coeffs.typed_data(),
				sin_coeffs.typed_data(),
				first,
				second,
				shape.rows,
				shape.features,
				shape.features / shape.groups,
				shape.harmonics,
				frequency
			);
	});

	return ffi::Error::Success();
}

template <int output>
ffi::Error fourier_backward(
	cudaStream_t stream,
	const float* grad_first,
	const float* grad_second,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	float frequency,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_cos,
	ffi::ResultBuffer<ffi::F32> grad_sin
) {
	FourierShape shape;
	ffi::Error error = fourier_shape(x, cos_coeffs, sin_coeffs, shape);

	if (error.failure()) {
		return error;
	}

	if (shape.rows == 0) {
		cudaMemsetAsync(grad_cos->typed_data(), 0, cos_coeffs.element_count() * sizeof(float), stream);
		cudaMemsetAsync(grad_sin->typed_data(), 0, sin_coeffs.element_count() * sizeof(float), stream);

		return ffi::Error::Success();
	}

	int group_size = shape.features / shape.groups;
	BackwardLaunch launch = backward_launch(shape.rows, shape.groups, group_size);
	PartialSums cos_partials(stream, launch.grid.x, cos_coeffs.element_count());
	PartialSums sin_partials(stream, launch.grid.x, sin_coeffs.element_count());

	dispatch_capacity(shape.harmonics, [&](auto harmonic_capacity) {
		fourier_backward_kernel<harmonic_capacity.value, output>
			<<<launch.grid, launch.block, 0, stream>>>(
				grad_first,
				grad_second,
				x.typed_data(),
				cos_coeffs.typed_data(),
				sin_coeffs.typed_data(),
				grad_x->typed_data(),
				cos_partials.data,
				sin_partials.data,
				shape.rows,
				shape.features,
				group_size,
				launch.rows_per_block,
				shape.harmonics,
				frequency
			);
	});

	cos_partials.reduce_into(grad_cos->typed_data());
	sin_partials.reduce_into(grad_sin->typed_data());

	return ffi::Error::Success();
}

ffi::Error fourier_value(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> value,
	float frequency
) {
	return fourier_forward<value_only>(
		stream,
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		value->typed_data(),
		nullptr
	);
}

ffi::Error fourier_value_and_derivative(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> value,
	ffi::ResultBuffer<ffi::F32> derivative,
	float frequency
) {
	return fourier_forward<value_and_derivative>(
		stream,
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		value->typed_data(),
		derivative->typed_data()
	);
}

ffi::Error fourier_shift_features(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> output,
	float frequency
) {
	return fourier_forward<shift_features>(
		stream,
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		output->typed_data(),
		nullptr
	);
}

ffi::Error fourier_value_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_cos,
	ffi::ResultBuffer<ffi::F32> grad_sin,
	float frequency
) {
	return fourier_backward<value_only>(
		stream,
		grad_value.typed_data(),
		nullptr,
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		grad_x,
		grad_cos,
		grad_sin
	);
}

ffi::Error fourier_value_and_derivative_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> grad_derivative,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_cos,
	ffi::ResultBuffer<ffi::F32> grad_sin,
	float frequency
) {
	return fourier_backward<value_and_derivative>(
		stream,
		grad_value.typed_data(),
		grad_derivative.typed_data(),
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		grad_x,
		grad_cos,
		grad_sin
	);
}

ffi::Error fourier_shift_features_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_features,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> cos_coeffs,
	ffi::Buffer<ffi::F32> sin_coeffs,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_cos,
	ffi::ResultBuffer<ffi::F32> grad_sin,
	float frequency
) {
	return fourier_backward<shift_features>(
		stream,
		grad_features.typed_data(),
		nullptr,
		x,
		cos_coeffs,
		sin_coeffs,
		frequency,
		grad_x,
		grad_cos,
		grad_sin
	);
}

// clang-format off
using Stream = ffi::PlatformStream<cudaStream_t>;
using Input = ffi::Buffer<ffi::F32>;
using Output = ffi::Buffer<ffi::F32>;

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierValue,
	fourier_value,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Attr<float>("frequency")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierValueAndDerivative,
	fourier_value_and_derivative,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
		.Attr<float>("frequency")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierShiftFeatures,
	fourier_shift_features,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Attr<float>("frequency")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierValueBackward,
	fourier_value_backward,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
		.Ret<Output>()
		.Attr<float>("frequency")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierValueAndDerivativeBackward,
	fourier_value_and_derivative_backward,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
		.Ret<Output>()
		.Attr<float>("frequency")
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	FourierShiftFeaturesBackward,
	fourier_shift_features_backward,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
		.Ret<Output>()
		.Attr<float>("frequency")
);
// clang-format on
