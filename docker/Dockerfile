# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime
FROM ${BASE_IMAGE}

ARG BACKEND=cuda
ARG TORCH_INDEX=""
ARG TORCH_SPEC="torch"
ARG INSTALL_BITSANDBYTES=auto
ARG BNB_ROCM_ARCH=""

ENV PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    CROWDGPT_DATA_DIR=/data \
    HF_HOME=/data/hf_home \
    TORCH_HOME=/data/torch_home \
    CUDA_CACHE_PATH=/data/cuda_cache \
    XDG_CACHE_HOME=/data/cache \
    HOME=/home/crowd

# gosu: drop root; ca-certificates/curl: HTTPS & diagnostics.
# On XPU builds, install the Intel Level Zero loader and OpenCL ICD loader.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gosu ca-certificates curl \
 && if ! command -v python >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then \
      ln -s "$(command -v python3)" /usr/local/bin/python; \
    fi \
 && if [ "${BACKEND}" = "xpu" ]; then \
      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libze1 ocl-icd-libopencl1 || true; \
    fi \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies before copying repo code so code edits keep the pip layer cached.
COPY requirements.txt /tmp/requirements.txt
COPY --chmod=0755 docker/install-deps.sh /usr/local/bin/install-deps.sh
# The Ubuntu 24.04 base marks its system Python as externally managed (PEP 668);
# the container intentionally owns that Python.
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_CACHE_DIR=/root/.cache/pip \
    PIP_BREAK_SYSTEM_PACKAGES=1 /usr/local/bin/install-deps.sh \
      --backend "${BACKEND}" \
      --torch-index "${TORCH_INDEX}" \
      --torch-spec "${TORCH_SPEC}" \
      --bitsandbytes "${INSTALL_BITSANDBYTES}" \
      --bnb-rocm-arch "${BNB_ROCM_ARCH}" \
 && rm -f /tmp/requirements.txt /tmp/requirements.docker.txt

# PyTorch 2.14 ships its CUDA toolkit under nvidia/cu13; expose it at the standard
# path so the CrowdGPT v2 engine finds its headers, NVRTC and cuBLAS libraries.
RUN P=$(python -c "import sysconfig; print(sysconfig.get_paths()['platlib'])") \
 && if [ -d "$P/nvidia/cu13" ]; then \
      mkdir -p /usr/local/cuda \
      && ln -sfn "$P/nvidia/cu13/lib" /usr/local/cuda/lib64 \
      && ln -sfn "$P/nvidia/cu13/include" /usr/local/cuda/include; \
    fi
ENV CUDA_PATH=/usr/local/cuda \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

# Copy application code into /app (read-only at runtime; persistent state lives in /data).
COPY . /app

RUN mkdir -p /data/checkpoints /data/hf_home /data/torch_home /data/cache \
 && rm -rf /app/checkpoints \
 && ln -sfn /data/checkpoints /app/checkpoints \
 && (id -u crowd >/dev/null 2>&1 || useradd -m -s /bin/bash crowd) \
 && groupadd -f video \
 && groupadd -f render \
 && usermod -aG video,render crowd \
 && chown -R crowd:crowd /app /data /home/crowd

VOLUME ["/data"]

COPY --chmod=0755 docker/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD []
