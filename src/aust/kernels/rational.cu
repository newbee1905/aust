// Version-A PAU (Molina et al. 2020; the form KAT's kernel computes), per group:
//   F(x) = P(x) / Q(x),  P = sum_{i<m} a_i x^i,  Q = 1 + |x| H(|x|),  H(t) = sum_{i<n} |b_i| t^i.
// Forward, F with F' (for the first-order shift), and their tiled backward passes. The
// coefficients of a thread's group live in registers, zero-padded to the capacity, so Horner's
// loops have a compile-time length and need no bounds checks.
#include "common.cuh"

template <int numerator_capacity, int denominator_capacity>
struct RationalCoefficients {
	float numerator[numerator_capacity];
	float abs_denominator[denominator_capacity];
	float sign_denominator[denominator_capacity];
};

template <int numerator_capacity, int denominator_capacity>
__device__ __forceinline__ auto load_rational(
	const float* __restrict__ numerator,
	const float* __restrict__ denominator,
	int group,
	int numerator_count,
	int denominator_count
) {
	RationalCoefficients<numerator_capacity, denominator_capacity> coefficients;

#pragma unroll
	for (int i = 0; i < numerator_capacity; ++i) {
		coefficients.numerator[i] =
			i < numerator_count ? numerator[group * numerator_count + i] : 0.0f;
	}

#pragma unroll
	for (int i = 0; i < denominator_capacity; ++i) {
		float value = i < denominator_count ? denominator[group * denominator_count + i] : 0.0f;

		coefficients.abs_denominator[i] = fabsf(value);
		coefficients.sign_denominator[i] = value < 0.0f ? -1.0f : 1.0f;
	}

	return coefficients;
}

struct RationalTerms {
	float p;
	float dp;
	float d2p;
	float q;
	float dq;
	float d2q;
};

// Horner evaluation of P, Q and their derivatives in x (second derivatives if requested).
template <bool second, int numerator_capacity, int denominator_capacity>
__device__ __forceinline__ RationalTerms rational_terms(
	const RationalCoefficients<numerator_capacity, denominator_capacity>& coefficients,
	int numerator_count,
	int denominator_count,
	float x
) {
	float abs_x = fabsf(x);
	float sign_x = x < 0.0f ? -1.0f : 1.0f;

	float p = 0.0f;
	float dp = 0.0f;
	float d2p = 0.0f;

#pragma unroll
	for (int i = numerator_capacity - 1; i >= 0; --i) {
		if (i >= numerator_count) {
			continue;
		}

		if (second) {
			d2p = fmaf(d2p, x, 2.0f * dp);
		}

		dp = fmaf(dp, x, p);
		p = fmaf(p, x, coefficients.numerator[i]);
	}

	float h = 0.0f;
	float dh = 0.0f;
	float d2h = 0.0f;

#pragma unroll
	for (int i = denominator_capacity - 1; i >= 0; --i) {
		if (i >= denominator_count) {
			continue;
		}

		if (second) {
			d2h = fmaf(d2h, abs_x, 2.0f * dh);
		}

		dh = fmaf(dh, abs_x, h);
		h = fmaf(h, abs_x, coefficients.abs_denominator[i]);
	}

	RationalTerms terms;
	terms.p = p;
	terms.dp = dp;
	terms.d2p = d2p;
	terms.q = fmaf(h, abs_x, 1.0f);
	terms.dq = sign_x * fmaf(dh, abs_x, h);
	terms.d2q = second ? fmaf(d2h, abs_x, 2.0f * dh) : 0.0f;

	return terms;
}

template <int numerator_capacity, int denominator_capacity, bool with_derivative>
__global__ void rational_forward_kernel(
	const float* __restrict__ x,
	const float* __restrict__ numerator,
	const float* __restrict__ denominator,
	float* __restrict__ value,
	float* __restrict__ derivative,
	int64_t rows,
	int features,
	int group_size,
	int numerator_count,
	int denominator_count
) {
	int feature = blockIdx.x * blockDim.x + threadIdx.x;

	if (feature >= features) {
		return;
	}

	auto coefficients = load_rational<numerator_capacity, denominator_capacity>(
		numerator,
		denominator,
		feature / group_size,
		numerator_count,
		denominator_count
	);

	int64_t row_stride = (int64_t)gridDim.y * blockDim.y;

	for (int64_t row = blockIdx.y * blockDim.y + threadIdx.y; row < rows; row += row_stride) {
		int64_t index = row * features + feature;

		RationalTerms terms =
			rational_terms<false>(coefficients, numerator_count, denominator_count, x[index]);

		float inverse_q = 1.0f / terms.q;
		float ratio = terms.p * inverse_q;

		value[index] = ratio;

		if (with_derivative) {
			derivative[index] = (terms.dp - ratio * terms.dq) * inverse_q;
		}
	}
}

// Backward of F (grad_derivative == nullptr) or of (F, F'). Per element:
//   d a_i = x^i u + i x^(i-1) v,  d |b_i| = |x|^(i+1) w + sgn(x) (i+1) |x|^i z.
// All terms use ratios to Q, which stay O(1) where P and Q grow like |x|^order.
template <int numerator_capacity, int denominator_capacity, bool with_derivative>
__global__ void rational_backward_kernel(
	const float* __restrict__ grad_value,
	const float* __restrict__ grad_derivative,
	const float* __restrict__ x,
	const float* __restrict__ numerator,
	const float* __restrict__ denominator,
	float* __restrict__ grad_x,
	float* __restrict__ grad_numerator,
	float* __restrict__ grad_denominator,
	int64_t rows,
	int features,
	int group_size,
	int64_t rows_per_block,
	int numerator_count,
	int denominator_count
) {
	int group = blockIdx.y;

	auto coefficients = load_rational<numerator_capacity, denominator_capacity>(
		numerator,
		denominator,
		group,
		numerator_count,
		denominator_count
	);

	float local_numerator[numerator_capacity] = {};
	float local_denominator[denominator_capacity] = {};

	int64_t first_row = (int64_t)blockIdx.x * rows_per_block;
	int64_t last_row = min(first_row + rows_per_block, rows);

	for (int column = threadIdx.x; column < group_size; column += blockDim.x) {
		int feature = group * group_size + column;

		for (int64_t row = first_row + threadIdx.y; row < last_row; row += blockDim.y) {
			int64_t index = row * features + feature;

			float x_value = x[index];
			float abs_x = fabsf(x_value);
			float sign_x = x_value < 0.0f ? -1.0f : 1.0f;

			float g_value = grad_value[index];
			float g_derivative = with_derivative ? grad_derivative[index] : 0.0f;

			RationalTerms terms = rational_terms<with_derivative>(
				coefficients,
				numerator_count,
				denominator_count,
				x_value
			);

			float inverse_q = 1.0f / terms.q;
			float p = terms.p * inverse_q;
			float dp = terms.dp * inverse_q;
			float dq = terms.dq * inverse_q;

			float first = dp - p * dq;
			float d2p = terms.d2p * inverse_q;
			float d2q = terms.d2q * inverse_q;
			float second = d2p - 2.0f * dp * dq - p * d2q + 2.0f * p * dq * dq;
			grad_x[index] = g_value * first + g_derivative * second;

			float u = (g_value - g_derivative * dq) * inverse_q;
			float v = g_derivative * inverse_q;
			float w = (2.0f * g_derivative * p * dq - g_value * p - g_derivative * dp) * inverse_q;
			float z = -g_derivative * p * inverse_q * sign_x;

			float power = 1.0f;
			float previous_power = 0.0f;

#pragma unroll
			for (int i = 0; i < numerator_capacity; ++i) {
				if (i >= numerator_count) {
					break;
				}

				local_numerator[i] += power * u + (float)i * previous_power * v;

				previous_power = power;
				power *= x_value;
			}

			float abs_power = abs_x;
			float previous_abs_power = 1.0f;

#pragma unroll
			for (int i = 0; i < denominator_capacity; ++i) {
				if (i >= denominator_count) {
					break;
				}

				local_denominator[i] += abs_power * w + (float)(i + 1) * previous_abs_power * z;

				previous_abs_power = abs_power;
				abs_power *= abs_x;
			}
		}
	}

#pragma unroll
	for (int i = 0; i < denominator_capacity; ++i) {
		local_denominator[i] *= coefficients.sign_denominator[i];
	}

	block_reduce_store(local_numerator, numerator_count, grad_numerator + group * numerator_count);
	block_reduce_store(
		local_denominator,
		denominator_count,
		grad_denominator + group * denominator_count
	);
}

struct RationalShape {
	int64_t rows;
	int features;
	int groups;
	int numerator_count;
	int denominator_count;
};

ffi::Error rational_shape(
	ffi::Buffer<ffi::F32>& x,
	ffi::Buffer<ffi::F32>& numerator,
	ffi::Buffer<ffi::F32>& denominator,
	RationalShape& shape
) {
	ffi::Error error =
		check_group_shapes(x.dimensions(), numerator.dimensions(), denominator.dimensions());

	if (error.failure()) {
		return error;
	}

	shape.features = (int)last_dimension(x.dimensions());
	shape.rows = x.element_count() / shape.features;
	shape.groups = (int)numerator.dimensions()[0];
	shape.numerator_count = (int)numerator.dimensions()[1];
	shape.denominator_count = (int)denominator.dimensions()[1];

	if (shape.numerator_count > max_capacity || shape.denominator_count > max_capacity) {
		return ffi::Error::InvalidArgument("rational order must be at most 32");
	}

	return ffi::Error::Success();
}

template <bool with_derivative>
ffi::Error rational_forward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> value,
	float* derivative
) {
	RationalShape shape;
	ffi::Error error = rational_shape(x, numerator, denominator, shape);

	if (error.failure() || shape.rows == 0) {
		return error;
	}

	ForwardLaunch launch = forward_launch(shape.rows, shape.features);

	dispatch_capacity(shape.numerator_count, [&](auto numerator_capacity) {
		dispatch_capacity(shape.denominator_count, [&](auto denominator_capacity) {
			rational_forward_kernel<
				numerator_capacity.value,
				denominator_capacity.value,
				with_derivative><<<launch.grid, launch.block, 0, stream>>>(
				x.typed_data(),
				numerator.typed_data(),
				denominator.typed_data(),
				value->typed_data(),
				derivative,
				shape.rows,
				shape.features,
				shape.features / shape.groups,
				shape.numerator_count,
				shape.denominator_count
			);
		});
	});

	return ffi::Error::Success();
}

template <bool with_derivative>
ffi::Error rational_backward(
	cudaStream_t stream,
	const float* grad_value,
	const float* grad_derivative,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_numerator,
	ffi::ResultBuffer<ffi::F32> grad_denominator
) {
	RationalShape shape;
	ffi::Error error = rational_shape(x, numerator, denominator, shape);

	if (error.failure()) {
		return error;
	}

	if (shape.rows == 0) {
		cudaMemsetAsync(grad_numerator->typed_data(), 0, numerator.element_count() * sizeof(float), stream);
		cudaMemsetAsync(grad_denominator->typed_data(), 0, denominator.element_count() * sizeof(float), stream);

		return ffi::Error::Success();
	}

	int group_size = shape.features / shape.groups;
	BackwardLaunch launch = backward_launch(shape.rows, shape.groups, group_size);
	PartialSums numerator_partials(stream, launch.grid.x, numerator.element_count());
	PartialSums denominator_partials(stream, launch.grid.x, denominator.element_count());

	dispatch_capacity(shape.numerator_count, [&](auto numerator_capacity) {
		dispatch_capacity(shape.denominator_count, [&](auto denominator_capacity) {
			rational_backward_kernel<
				numerator_capacity.value,
				denominator_capacity.value,
				with_derivative><<<launch.grid, launch.block, 0, stream>>>(
				grad_value,
				grad_derivative,
				x.typed_data(),
				numerator.typed_data(),
				denominator.typed_data(),
				grad_x->typed_data(),
				numerator_partials.data,
				denominator_partials.data,
				shape.rows,
				shape.features,
				group_size,
				launch.rows_per_block,
				shape.numerator_count,
				shape.denominator_count
			);
		});
	});

	numerator_partials.reduce_into(grad_numerator->typed_data());
	denominator_partials.reduce_into(grad_denominator->typed_data());

	return ffi::Error::Success();
}

ffi::Error rational_value(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> value
) {
	return rational_forward<false>(stream, x, numerator, denominator, value, nullptr);
}

ffi::Error rational_value_and_derivative(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> value,
	ffi::ResultBuffer<ffi::F32> derivative
) {
	return rational_forward<true>(
		stream,
		x,
		numerator,
		denominator,
		value,
		derivative->typed_data()
	);
}

ffi::Error rational_value_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_numerator,
	ffi::ResultBuffer<ffi::F32> grad_denominator
) {
	return rational_backward<false>(
		stream,
		grad_value.typed_data(),
		nullptr,
		x,
		numerator,
		denominator,
		grad_x,
		grad_numerator,
		grad_denominator
	);
}

ffi::Error rational_value_and_derivative_backward(
	cudaStream_t stream,
	ffi::Buffer<ffi::F32> grad_value,
	ffi::Buffer<ffi::F32> grad_derivative,
	ffi::Buffer<ffi::F32> x,
	ffi::Buffer<ffi::F32> numerator,
	ffi::Buffer<ffi::F32> denominator,
	ffi::ResultBuffer<ffi::F32> grad_x,
	ffi::ResultBuffer<ffi::F32> grad_numerator,
	ffi::ResultBuffer<ffi::F32> grad_denominator
) {
	return rational_backward<true>(
		stream,
		grad_value.typed_data(),
		grad_derivative.typed_data(),
		x,
		numerator,
		denominator,
		grad_x,
		grad_numerator,
		grad_denominator
	);
}

// clang-format off
using Stream = ffi::PlatformStream<cudaStream_t>;
using Input = ffi::Buffer<ffi::F32>;
using Output = ffi::Buffer<ffi::F32>;

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	RationalValue,
	rational_value,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	RationalValueAndDerivative,
	rational_value_and_derivative,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	RationalValueBackward,
	rational_value_backward,
	ffi::Ffi::Bind()
		.Ctx<Stream>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Arg<Input>()
		.Ret<Output>()
		.Ret<Output>()
		.Ret<Output>()
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
	RationalValueAndDerivativeBackward,
	rational_value_and_derivative_backward,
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
);
// clang-format on
