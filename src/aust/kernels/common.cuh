// Shared pieces of the group-basis kernels.
//
// Threads are laid out over (rows, features): consecutive threads take consecutive features, so
// every load and store coalesces, and a thread keeps one feature (hence one group) for all the
// rows it visits. Its group is one 32-bit division, and its coefficients sit in registers.
//
// The backward pass follows the tiled backward of FlashKAT (Raffel and Chen, AAAI 2026): a block
// covers one group over a range of rows, every thread accumulates the coefficient gradients of its
// elements in registers, and the block reduces them. FlashKAT then issues one atomicAdd per
// coefficient per block, whose order varies between calls, so the gradients are not
// reproducible. Here every block stores its sums in its own slot of a partial-sum buffer, and a
// second kernel adds the slots in block order: the gradients are bitwise reproducible. Row ranges are sized for about `blocks_per_multiprocessor` blocks per SM in
// total, so small layers keep the GPU busy, and grow up to `elements_per_thread` elements per
// thread, so large layers issue fewer atomics.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

constexpr int forward_threads = 256;
constexpr int backward_threads = 128;
constexpr int warp_size = 32;
constexpr int max_capacity = 32;
constexpr int elements_per_thread = 32;
constexpr int blocks_per_multiprocessor = 4;
constexpr int max_grid_rows = 65535;

template <int value>
using IntConstant = std::integral_constant<int, value>;

// Calls launch(IntConstant<capacity>{}) with the smallest of 8, 16, 32 that holds count.
template <typename Launch>
void dispatch_capacity(int count, Launch&& launch) {
	if (count <= 8) {
		launch(IntConstant<8>{});
	} else if (count <= 16) {
		launch(IntConstant<16>{});
	} else {
		launch(IntConstant<32>{});
	}
}

inline int next_power_of_two(int value) {
	int power = 1;

	while (power < value) {
		power *= 2;
	}

	return power;
}

inline int64_t ceil_divide(int64_t numerator, int64_t denominator) {
	return (numerator + denominator - 1) / denominator;
}

// Threads per block along features and along rows, for a block of `threads` threads.
inline dim3 thread_layout(int64_t features, int threads) {
	int feature_threads =
		std::min(next_power_of_two((int)std::min<int64_t>(features, threads)), threads);

	return dim3(feature_threads, threads / feature_threads);
}

struct ForwardLaunch {
	dim3 grid;
	dim3 block;
};

inline ForwardLaunch forward_launch(int64_t rows, int64_t features) {
	dim3 block = thread_layout(features, forward_threads);
	int64_t row_blocks = std::min<int64_t>(ceil_divide(rows, block.y), max_grid_rows);

	return ForwardLaunch{dim3(ceil_divide(features, block.x), row_blocks), block};
}

struct BackwardLaunch {
	dim3 grid;
	dim3 block;
	int64_t rows_per_block;
};

inline int multiprocessor_count() {
	static int count = 0;

	if (count == 0) {
		int device = 0;
		cudaGetDevice(&device);
		cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
	}

	return count;
}

// One block per (row range, group): enough row ranges to fill the GPU, each no longer than
// elements_per_thread elements per thread.
inline BackwardLaunch backward_launch(int64_t rows, int64_t groups, int64_t group_size) {
	dim3 block = thread_layout(group_size, backward_threads);

	int64_t blocks_per_group =
		ceil_divide((int64_t)multiprocessor_count() * blocks_per_multiprocessor, groups);
	int64_t longest = ceil_divide((int64_t)backward_threads * elements_per_thread, group_size);

	int64_t rows_per_block = std::max<int64_t>(ceil_divide(rows, blocks_per_group), block.y);
	rows_per_block = std::min<int64_t>(rows_per_block, std::max<int64_t>(longest, block.y));
	rows_per_block = ceil_divide(rows_per_block, block.y) * block.y;

	return BackwardLaunch{dim3(ceil_divide(rows, rows_per_block), groups), block, rows_per_block};
}

// One halving step of the transpose reduction: lanes with the `offset` bit set keep the upper half
// of the slots, the others the lower half, and each adds its partner's copy of the kept half.
template <int offset>
__device__ __forceinline__ void transpose_step(float (&values)[warp_size], int lane) {
	bool upper = lane & offset;

#pragma unroll
	for (int index = 0; index < offset; ++index) {
		float send = upper ? values[index] : values[index + offset];
		float keep = upper ? values[index + offset] : values[index];

		values[index] = keep + __shfl_xor_sync(0xffffffffu, send, offset);
	}
}

// Lane l returns the warp's sum of values[l]: recursive halving, 31 shuffles in all, where a
// reduction per value would need 5 shuffles for each of the 32 values. Every step has a
// compile-time offset, so the array stays in registers.
__device__ __forceinline__ float warp_transpose_reduce(float (&values)[warp_size], int lane) {
	transpose_step<16>(values, lane);
	transpose_step<8>(values, lane);
	transpose_step<4>(values, lane);
	transpose_step<2>(values, lane);
	transpose_step<1>(values, lane);

	return values[0];
}

// Stores the block's sum of local[i] in its slot of the partial buffer for i < count: a transpose
// reduction in every warp, then lane i of warp 0 sums the warps in a fixed order. `target` points
// at the block row's group (partials + group * count); the slot of row block b lies b * groups *
// count further. Every thread of the block must call it.
template <int capacity>
__device__ void block_reduce_store(
	const float (&local)[capacity],
	int count,
	float* __restrict__ target
) {
	constexpr int warps = backward_threads / warp_size;
	constexpr int chunks = (capacity + warp_size - 1) / warp_size;
	__shared__ float partial[chunks][warps][warp_size];

	int thread = threadIdx.y * blockDim.x + threadIdx.x;
	int lane = thread % warp_size;
	int warp = thread / warp_size;

	__syncthreads();

#pragma unroll
	for (int chunk = 0; chunk < chunks; ++chunk) {
		float values[warp_size];

#pragma unroll
		for (int index = 0; index < warp_size; ++index) {
			values[index] =
				chunk * warp_size + index < capacity ? local[chunk * warp_size + index] : 0.0f;
		}

		partial[chunk][warp][lane] = warp_transpose_reduce(values, lane);
	}

	__syncthreads();

	if (warp != 0) {
		return;
	}

#pragma unroll
	for (int chunk = 0; chunk < chunks; ++chunk) {
		int index = chunk * warp_size + lane;

		if (index < count) {
			float sum = 0.0f;

#pragma unroll
			for (int other = 0; other < warps; ++other) {
				sum += partial[chunk][other][lane];
			}

			target[(int64_t)blockIdx.x * gridDim.y * count + index] = sum;
		}
	}
}

static __global__ void sum_partials_kernel(const float* __restrict__ partials, int64_t blocks, int64_t size, float* __restrict__ out) {
	int64_t index = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

	if (index >= size) {
		return;
	}

	float sum = 0.0f;

	for (int64_t block = 0; block < blocks; ++block) {
		sum += partials[block * size + index];
	}

	out[index] = sum;
}

// The per-block partial sums of one coefficient array of shape (groups, count): allocated on the
// stream for `blocks` row blocks, then added in block order into the gradient and freed.
struct PartialSums {
	float* data = nullptr;
	int64_t blocks;
	int64_t size;
	cudaStream_t stream;

	PartialSums(cudaStream_t stream, int64_t blocks, int64_t size) : blocks(blocks), size(size), stream(stream) {
		cudaMallocAsync(&data, std::max<int64_t>(blocks * size, 1) * sizeof(float), stream);
	}

	void reduce_into(float* out) {
		int threads = 256;
		sum_partials_kernel<<<(unsigned)ceil_divide(size, threads), threads, 0, stream>>>(data, blocks, size, out);
		cudaFreeAsync(data, stream);
	}
};

// x is (..., features) with rank >= 1; the coefficients are (groups, count), the groups split
// the features.
inline ffi::Error check_group_shapes(
	ffi::Span<const int64_t> x,
	ffi::Span<const int64_t> first,
	ffi::Span<const int64_t> second
) {
	if (x.size() < 1) {
		return ffi::Error::InvalidArgument("x must have rank >= 1");
	}

	if (first.size() != 2 || second.size() != 2 || first[0] != second[0]) {
		return ffi::Error::InvalidArgument(
			"coefficients must be (groups, count) with equal groups"
		);
	}

	int64_t features = x[x.size() - 1];

	if (first[0] <= 0 || features <= 0 || features % first[0] != 0) {
		return ffi::Error::InvalidArgument("the last dimension of x must split into the groups");
	}

	return ffi::Error::Success();
}

inline int64_t last_dimension(ffi::Span<const int64_t> dims) {
	return dims[dims.size() - 1];
}
