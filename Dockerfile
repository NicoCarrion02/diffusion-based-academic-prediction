FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

LABEL description="Diffusion-Based Academic Performance Prediction (PISA 2022)"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    LD_PRELOAD=/opt/conda/lib/libiconv.so

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    unzip \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install (preserve base image CUDA PyTorch wheels)
COPY requirements.txt /workspace/requirements.txt
RUN pip install --upgrade pip setuptools wheel && \
    grep -Ev '^(torch|torchvision|torchaudio)([=<>!~]|$)' /workspace/requirements.txt > /tmp/requirements-docker.txt && \
    pip install -r /tmp/requirements-docker.txt && \
    rm -f /tmp/requirements-docker.txt

# Copy source code, configuration, and unit tests
COPY configs/ /workspace/configs/
COPY src/ /workspace/src/
COPY tests/ /workspace/tests/
COPY run.py /workspace/run.py
COPY README.md /workspace/README.md

# Default entrypoint
CMD ["python", "run.py", "--step", "all"]
