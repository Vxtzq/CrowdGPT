# syntax=docker/dockerfile:1.7
#
# ROCm base image for one GPU family: PyTorch + bitsandbytes, without the CrowdGPT code.
# The main Dockerfile builds on top of it through BASE_IMAGE. It replaces rocm/pytorch, which
# carries every GPU's kernels in a single 12 GB layer (GHCR accepts at most 10 GB per layer).
#
#   podman build -f docker/rocm-base.Dockerfile --build-arg GFX_TARGETS="gfx1200 gfx1201" \
#     -t crowdgpt-rocm-base:gfx120x docker

ARG PYTHON_IMAGE=python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

FROM ${PYTHON_IMAGE} AS torch
# Space-separated GPU targets; each needs a torch "device-<target>" extra in AMD's index.
ARG GFX_TARGETS
ARG ROCM_VERSION=10.2.0
ARG TORCH_VERSION=2.15.0
ARG ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/
# libgomp1: torch links against it and the slim image does not have it.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*
RUN set -eu; \
    [ -n "${GFX_TARGETS}" ] || { echo "GFX_TARGETS is required" >&2; exit 1; }; \
    extras=""; \
    for g in ${GFX_TARGETS}; do extras="${extras:+$extras,}device-$g"; done; \
    python -m pip install --no-cache-dir --index-url "${ROCM_INDEX}" \
      "torch[${extras}]==${TORCH_VERSION}+rocm${ROCM_VERSION}"

# The ROCm compiler and headers are only needed to build bitsandbytes, so they stay here.
FROM torch AS bnb
ARG GFX_TARGETS
ARG ROCM_VERSION=10.2.0
ARG ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/
RUN python -m pip install --no-cache-dir --index-url "${ROCM_INDEX}" "rocm[devel]==${ROCM_VERSION}"
COPY install-deps.sh /usr/local/bin/install-deps.sh
# install-deps.sh also installs the requirements file; the real one belongs to the main Dockerfile.
RUN set -eu; \
    echo packaging > /tmp/requirements.txt; \
    bash /usr/local/bin/install-deps.sh --backend rocm --bitsandbytes source \
      --bnb-rocm-arch "$(echo ${GFX_TARGETS} | tr ' ' ';')"; \
    mkdir /out; \
    cp -r "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"/bitsandbytes* /out/

FROM torch
# gcc: the client always compiles its blocks (torch.compile, inductor), and Triton builds a small C
# launcher for each kernel. Without a compiler every start logs "Failed to find C compiler" and the
# blocks run eager. Measured on gfx1151, batch 2, sequence 2048: 1,598 -> 2,572 tok/s (#262).
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*
# torch's OpenBLAS is built without OpenMP but gets called from torch's OpenMP threads, where it
# prints "Detect OpenMP Loop and this application may hang" per call. One BLAS thread avoids both.
ENV OPENBLAS_NUM_THREADS=1
RUN python -m pip install --no-cache-dir numpy packaging
COPY --from=bnb /out/ /usr/local/lib/python3.12/site-packages/
# Fail the build, not the user's first start, when a shared library is missing. Without a GPU
# bitsandbytes itself picks its CPU library, so load the ROCm one directly.
RUN python -c "import ctypes, glob, torch; assert torch.version.hip; \
libs = glob.glob('/usr/local/lib/python3.12/site-packages/bitsandbytes/libbitsandbytes_rocm*.so'); \
assert len(libs) == 1, libs; ctypes.CDLL(libs[0]); print('ok', torch.__version__, libs[0])"
# The same for torch.compile: build triton's HIP bindings. Loading them needs a GPU.
RUN TRITON_CACHE_DIR=/tmp/triton python -c "import os; from triton.backends.amd import driver; \
from triton.runtime.build import compile_so_from_file; \
print('ok', compile_so_from_file(os.path.join(driver.dirname, 'driver.c'), 'hip_utils', include_dirs=driver.include_dirs))" \
 && rm -rf /tmp/triton
