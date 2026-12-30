"""Fused CUDA kernels for the version-A PAU, the Fourier basis and the Appell (Hermite, Taylor)
bases, called through the XLA FFI.
The backward kernels follow FlashKAT's tiled backward (Raffel and Chen, AAAI 2026): one block
per (row tile, group), per-thread gradient accumulators in registers, a warp-shuffle reduction,
and one atomicAdd per coefficient per tile instead of one per element.

Nothing is compiled at import: the kernels are built with nvcc on first use, for the GPU that
JAX runs on, into ~/.cache/aust/cuda."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

kernel_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), "kernels")
kernel_sources = [os.path.join(kernel_dir, name) for name in ("rational.cu", "fourier.cu", "appell.cu")]
cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "aust", "cuda")
max_capacity = 32

handler_names = (
	"RationalValue",
	"RationalValueAndDerivative",
	"RationalValueBackward",
	"RationalValueAndDerivativeBackward",
	"FourierValue",
	"FourierValueAndDerivative",
	"FourierShiftFeatures",
	"FourierValueBackward",
	"FourierValueAndDerivativeBackward",
	"FourierShiftFeaturesBackward",
	"AppellValue",
	"AppellValueAndDerivative",
	"AppellShiftFeatures",
	"AppellValueBackward",
	"AppellValueAndDerivativeBackward",
	"AppellShiftFeaturesBackward",
)

appell_families = {"hermite": 0, "taylor": 1}


def find_cuda_root():
	if os.environ.get("CUDA_HOME"):
		return os.environ["CUDA_HOME"]

	if shutil.which("nvcc"):
		return os.path.dirname(os.path.dirname(shutil.which("nvcc")))

	for entry in sys.path:
		nvidia_dir = os.path.join(entry, "nvidia")
		if not entry.endswith("site-packages") or not os.path.isdir(nvidia_dir):
			continue

		for name in sorted(os.listdir(nvidia_dir)):
			if os.path.isfile(os.path.join(nvidia_dir, name, "bin", "nvcc")):
				return os.path.join(nvidia_dir, name)

	raise RuntimeError("nvcc not found: install the `cuda` extra or set CUDA_HOME")


def glibc_declares_rsqrt():
	"""Whether the C library's math headers declare rsqrt (newer glibc, e.g. 2.43; not 2.39)."""
	for path in (
		"/usr/include/bits/mathcalls.h",
		"/usr/include/x86_64-linux-gnu/bits/mathcalls.h",
		"/usr/include/math.h",
	):
		if os.path.isfile(path):
			with open(path) as file:
				if "rsqrt" in file.read():
					return True

	return False


def rsqrt_header_shim(cuda_root, build_key):
	"""Newer glibc declares rsqrt/rsqrtf noexcept, which clashes with CUDA's
	crt/math_functions.h. Returns an include dir with a patched copy, or None. Without a glibc
	declaration the patch itself breaks the header, so it is applied only when glibc has one."""
	header = os.path.join(cuda_root, "include", "crt", "math_functions.h")
	if not os.path.isfile(header) or not glibc_declares_rsqrt():
		return None

	with open(header) as file:
		text = file.read()

	fixes = [("rsqrt(double x);", "rsqrt(double x) noexcept;"), ("rsqrtf(float x);", "rsqrtf(float x) noexcept;")]
	if not any(old in text for old, _ in fixes):
		return None

	shim_dir = os.path.join(cache_dir, f"include-{build_key}")
	if os.path.isdir(shim_dir):
		return shim_dir

	staging_dir = tempfile.mkdtemp(dir=cache_dir)
	include_dir = os.path.join(cuda_root, "include")

	for name in os.listdir(include_dir):
		if name != "crt":
			os.symlink(os.path.join(include_dir, name), os.path.join(staging_dir, name))

	os.mkdir(os.path.join(staging_dir, "crt"))
	for name in os.listdir(os.path.join(include_dir, "crt")):
		if name != "math_functions.h":
			os.symlink(os.path.join(include_dir, "crt", name), os.path.join(staging_dir, "crt", name))

	for old, new in fixes:
		text = text.replace(old, new)

	with open(os.path.join(staging_dir, "crt", "math_functions.h"), "w") as file:
		file.write(text)

	try:
		os.rename(staging_dir, shim_dir)
	except OSError:
		shutil.rmtree(staging_dir, ignore_errors=True)

	return shim_dir


def versioned_host_compilers():
	found = {}

	for path_dir in os.environ.get("PATH", "").split(os.pathsep):
		if not os.path.isdir(path_dir):
			continue

		for name in os.listdir(path_dir):
			base, _, version = name.rpartition("-")
			if base == "g++" and version.isdigit():
				found.setdefault(int(version), os.path.join(path_dir, name))

	return [found[version] for version in sorted(found, reverse=True)]


def gpu_architecture():
	"""Compute capability of the GPU JAX runs on, e.g. "89" for sm_89, "80" for an A100."""
	return jax.devices()[0].compute_capability.replace(".", "")


def build_key(cuda_root, architecture):
	digest = hashlib.sha256(f"{jaxlib.__version__}{os.path.realpath(cuda_root)}{architecture}".encode())

	for path in [*kernel_sources, os.path.join(kernel_dir, "common.cuh")]:
		with open(path, "rb") as file:
			digest.update(file.read())

	return digest.hexdigest()[:16]


def nvcc_command(cuda_root, architecture, key, output_path):
	lib_dir = os.path.join(cuda_root, "lib64")
	if not os.path.isdir(lib_dir):
		lib_dir = os.path.join(cuda_root, "lib")

	command = [os.path.join(cuda_root, "bin", "nvcc"), "-shared", "-Xcompiler", "-fPIC", "-std=c++17"]
	command += ["--cudart=shared", "-I", kernel_dir]
	command += ["-gencode", f"arch=compute_{architecture},code=[sm_{architecture},compute_{architecture}]"]

	shim_dir = rsqrt_header_shim(cuda_root, key)
	if shim_dir:
		command += ["-I", shim_dir]

	command += ["-I", os.path.join(os.path.dirname(jaxlib.__file__), "include"), "-L", lib_dir]
	command += ["-Xlinker", "-rpath", "-Xlinker", lib_dir, "-o", output_path, *kernel_sources]

	return command


def build_library():
	cuda_root = find_cuda_root()
	architecture = gpu_architecture()
	key = build_key(cuda_root, architecture)

	library_path = os.path.join(cache_dir, f"libaust-sm{architecture}-{key}.so")
	if os.path.isfile(library_path):
		return library_path

	os.makedirs(cache_dir, exist_ok=True)
	handle, staging_path = tempfile.mkstemp(dir=cache_dir, suffix=".so")
	os.close(handle)
	command = nvcc_command(cuda_root, architecture, key, staging_path)

	host_compilers = [None, *versioned_host_compilers()]
	if os.environ.get("CUDAHOSTCXX"):
		host_compilers = [os.environ["CUDAHOSTCXX"]]

	for host_compiler in host_compilers:
		host_flag = ["-ccbin", host_compiler] if host_compiler else []
		result = subprocess.run(command + host_flag, capture_output=True, text=True)

		if result.returncode == 0 or "unsupported GNU version" not in result.stdout + result.stderr:
			break

	if result.returncode != 0:
		if os.path.exists(staging_path):
			os.unlink(staging_path)

		raise RuntimeError(f"nvcc failed:\n{result.stdout}\n{result.stderr}")

	os.replace(staging_path, library_path)

	return library_path


@functools.cache
def register_kernels():
	library = ctypes.CDLL(build_library())

	for name in handler_names:
		jax.ffi.register_ffi_target(f"aust_{name}", jax.ffi.pycapsule(getattr(library, name)), platform="CUDA")


_backend_mode = os.environ.get("AUST_BACKEND", "xla").lower()


def set_backend(mode: str) -> None:
	global _backend_mode
	if mode not in ("auto", "xla", "cuda"):
		raise ValueError(f"unknown backend mode {mode!r}, expected 'xla', 'cuda' or 'auto'")
	_backend_mode = mode


def get_backend() -> str:
	return _backend_mode


def is_kernel_enabled():
	if _backend_mode == "cuda":
		return True
	if _backend_mode == "xla":
		return False
	return os.environ.get("AUST_CUDA_KERNELS", "").lower() in ("1", "true", "yes")


@functools.cache
def available():
	try:
		if jax.devices()[0].platform != "gpu":
			return False

		register_kernels()

		return True
	except Exception as error:
		print(f"aust: CUDA kernels unavailable, using XLA ({error})", file=sys.stderr)

		return False


def shape_of(*arrays):
	return tuple(jax.ShapeDtypeStruct(array.shape, jnp.float32) for array in arrays)


def ffi(name, outputs, *arrays, **attributes):
	register_kernels()

	return jax.ffi.ffi_call(f"aust_{name}", outputs, vmap_method="sequential")(*arrays, **attributes)


@jax.custom_vjp
def rational_value_f32(x, numerator, denominator):
	return ffi("RationalValue", shape_of(x)[0], x, numerator, denominator)


def rational_value_forward(x, numerator, denominator):
	return rational_value_f32(x, numerator, denominator), (x, numerator, denominator)


def rational_value_backward(saved, grad_value):
	return ffi("RationalValueBackward", shape_of(*saved), grad_value, *saved)


rational_value_f32.defvjp(rational_value_forward, rational_value_backward)


@jax.custom_vjp
def rational_value_and_derivative_f32(x, numerator, denominator):
	return ffi("RationalValueAndDerivative", shape_of(x, x), x, numerator, denominator)


def rational_value_and_derivative_forward(x, numerator, denominator):
	return rational_value_and_derivative_f32(x, numerator, denominator), (x, numerator, denominator)


def rational_value_and_derivative_backward(saved, grads):
	return ffi("RationalValueAndDerivativeBackward", shape_of(*saved), grads[0], grads[1], *saved)


rational_value_and_derivative_f32.defvjp(rational_value_and_derivative_forward, rational_value_and_derivative_backward)


def make_fourier_call(name, output_shapes):
	@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
	def call(x, cos_coeffs, sin_coeffs, frequency):
		outputs = output_shapes(x, sin_coeffs)

		return ffi(name, outputs, x, cos_coeffs, sin_coeffs, frequency=np.float32(frequency))

	def forward(x, cos_coeffs, sin_coeffs, frequency):
		return call(x, cos_coeffs, sin_coeffs, frequency), (x, cos_coeffs, sin_coeffs)

	def backward(frequency, saved, grads):
		grads = grads if isinstance(grads, tuple) else (grads,)

		return ffi(f"{name}Backward", shape_of(*saved), *grads, *saved, frequency=np.float32(frequency))

	call.defvjp(forward, backward)

	return call


def value_shape(x, sin_coeffs):
	return shape_of(x)[0]


def value_and_derivative_shape(x, sin_coeffs):
	return shape_of(x, x)


def feature_shape(x, sin_coeffs):
	return jax.ShapeDtypeStruct((*x.shape[:-1], 2 * sin_coeffs.shape[-1] + 1, x.shape[-1]), jnp.float32)


fourier_value_f32 = make_fourier_call("FourierValue", value_shape)
fourier_value_and_derivative_f32 = make_fourier_call("FourierValueAndDerivative", value_and_derivative_shape)
fourier_shift_features_f32 = make_fourier_call("FourierShiftFeatures", feature_shape)


def make_appell_call(name, output_shapes):
	@functools.partial(jax.custom_vjp, nondiff_argnums=(2,))
	def call(x, coeffs, family):
		return ffi(name, output_shapes(x, coeffs), x, coeffs, family=np.int32(family))

	def forward(x, coeffs, family):
		return call(x, coeffs, family), (x, coeffs)

	def backward(family, saved, grads):
		grads = grads if isinstance(grads, tuple) else (grads,)

		return ffi(f"{name}Backward", shape_of(*saved), *grads, *saved, family=np.int32(family))

	call.defvjp(forward, backward)

	return call


def appell_feature_shape(x, coeffs):
	return jax.ShapeDtypeStruct((*x.shape[:-1], coeffs.shape[-1], x.shape[-1]), jnp.float32)


appell_value_f32 = make_appell_call("AppellValue", lambda x, coeffs: shape_of(x)[0])
appell_value_and_derivative_f32 = make_appell_call("AppellValueAndDerivative", lambda x, coeffs: shape_of(x, x))
appell_shift_features_f32 = make_appell_call("AppellShiftFeatures", appell_feature_shape)


def as_f32(*arrays):
	return [array.astype(jnp.float32) for array in arrays]


def rational_value(x, numerator, denominator):
	return rational_value_f32(*as_f32(x, numerator, denominator)).astype(x.dtype)


def rational_value_and_derivative(x, numerator, denominator):
	value, derivative = rational_value_and_derivative_f32(*as_f32(x, numerator, denominator))

	return value.astype(x.dtype), derivative.astype(x.dtype)


def fourier_value(x, cos_coeffs, sin_coeffs, frequency):
	return fourier_value_f32(*as_f32(x, cos_coeffs, sin_coeffs), frequency).astype(x.dtype)


def fourier_value_and_derivative(x, cos_coeffs, sin_coeffs, frequency):
	value, derivative = fourier_value_and_derivative_f32(*as_f32(x, cos_coeffs, sin_coeffs), frequency)

	return value.astype(x.dtype), derivative.astype(x.dtype)


def fourier_shift_features(x, cos_coeffs, sin_coeffs, frequency):
	return fourier_shift_features_f32(*as_f32(x, cos_coeffs, sin_coeffs), frequency).astype(x.dtype)


def appell_value(x, coeffs, family):
	return appell_value_f32(*as_f32(x, coeffs), appell_families[family]).astype(x.dtype)


def appell_value_and_derivative(x, coeffs, family):
	value, derivative = appell_value_and_derivative_f32(*as_f32(x, coeffs), appell_families[family])

	return value.astype(x.dtype), derivative.astype(x.dtype)


def appell_shift_features(x, coeffs, family):
	return appell_shift_features_f32(*as_f32(x, coeffs), appell_families[family]).astype(x.dtype)
