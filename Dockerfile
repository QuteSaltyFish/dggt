ARG PYTORCH="2.8.0"
ARG CUDA="12.9"
ARG CUDNN="9"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_NVCC_FLAGS="-Xfatbin -compress-all"

ARG CUDA_SM_LIST="8.6 8.9 12.0"
ENV CMAKE_CUDA_ARCHITECTURES=${CUDA_SM_LIST} \
    TORCH_CUDA_ARCH_LIST=${CUDA_SM_LIST}
ENV CPLUS_INCLUDE_PATH=/usr/local/cuda/include
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:$PATH
ENV FORCE_CUDA=1
ENV DEBIAN_FRONTEND=noninteractive

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential cmake ninja-build libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Fix numpy compatibility - upgrade pandas and sklearn for numpy 2.x
RUN pip install --no-cache-dir --upgrade pandas scikit-learn

# Install gsplat (CUDA extension for Gaussian splatting)
RUN MAX_JOBS=$(nproc) pip install --no-cache-dir git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0

# Install DGGT Python dependencies
RUN pip install --no-cache-dir \
    open3d \
    lpips \
    scikit-image \
    transformers \
    diffusers \
    typed-argument-parser \
    hydra-core \
    einops \
    peft \
    sophuspy \
    "python-box[all]~=7.0" \
    timm \
    huggingface_hub \
    h5py \
    trimesh \
    wandb \
    kornia \
    rich \
    av \
    imageio-ffmpeg \
    imageio \
    opencv-python \
    matplotlib \
    scipy \
    IPython

# Build pointops2 (3D point cloud operations)
COPY third_party/pointops2 /tmp/pointops2
WORKDIR /tmp/pointops2
RUN pip install . && rm -rf /tmp/pointops2

WORKDIR /workspace
CMD ["/bin/bash"]
