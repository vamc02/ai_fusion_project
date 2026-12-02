# This is an auto generated Dockerfile for ros:ros-base
# generated from docker_images_ros2/create_ros_image.Dockerfile.em
FROM ros:humble-ros-core-jammy

# install bootstrap tools
RUN apt-get update && apt-get install --no-install-recommends -y \
    build-essential \
    git \
    python3-colcon-common-extensions \
    python3-colcon-mixin \
    python3-rosdep \
    python3-vcstool \
    && rm -rf /var/lib/apt/lists/*

# bootstrap rosdep
RUN rosdep init && \
  rosdep update --rosdistro $ROS_DISTRO

# setup colcon mixin and metadata
RUN colcon mixin add default \
      https://raw.githubusercontent.com/colcon/colcon-mixin-repository/master/index.yaml && \
    colcon mixin update && \
    colcon metadata add default \
      https://raw.githubusercontent.com/colcon/colcon-metadata-repository/master/index.yaml && \
    colcon metadata update

# install ros2 packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-ros-base=0.10.0-1* \
    && rm -rf /var/lib/apt/lists/*


# ---------------------------------------------------------------------------
# CUDA 12.4 (matches the NV 24.05 stack) + Python ML / 3D packages
# ---------------------------------------------------------------------------

# CUDA runtime/compiler bits needed by PyCUDA (nvcc, cuda.h, libcuda stub)
# and ONNX Runtime GPU (cuBLAS, cuFFT, cuRAND, cuDNN 9)
RUN apt-get update && apt-get install -y --no-install-recommends wget ca-certificates \
    && wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
    cuda-nvcc-12-4 \
    cuda-cudart-dev-12-4 \
    cuda-driver-dev-12-4 \
    libcublas-12-4 \
    libcufft-12-4 \
    libcurand-12-4 \
    libcudnn9-cuda-12 \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda-12.4
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Python 3.10.12 (Ubuntu 22.04 system python), OpenCV 4.5.4 and SciPy 1.8.0 from apt,
# plus runtime libs for Open3D
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-dev \
    python3-pip \
    python3-opencv \
    python3-scipy \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel

# NumPy 1.26.4 + PyTorch 2.4.0 / Torchvision 0.19.0 (CUDA 12.4 wheels)
RUN python3 -m pip install --no-cache-dir \
    numpy==1.26.4 \
    torch==2.4.0 \
    torchvision==0.19.0 \
    --extra-index-url https://download.pytorch.org/whl/cu124

RUN python3 -m pip install --no-cache-dir \
    numpy==1.26.4 \
    open3d==0.18.0 \
    onnx==1.22.0 \
    onnxruntime-gpu==1.23.0 \
    pyquaternion==0.9.9 \
    transforms3d==0.4.2

# Extra CUDA headers/libs PyCUDA needs (cudaProfiler.h, curand headers + libcurand.so),
# and keep setuptools <80 for colcon-core
RUN apt-get update && apt-get install -y --no-install-recommends \
    cuda-profiler-api-12-4 \
    libcurand-dev-12-4 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir "setuptools>=30.3.0,<80"

# PyCUDA is built from source against CUDA 12.4 (link against the libcuda stub;
# the real driver is mounted at runtime by the NVIDIA container toolkit)
RUN LIBRARY_PATH=${CUDA_HOME}/lib64/stubs python3 -m pip install --no-cache-dir \
    --no-build-isolation pycuda==2022.2.2

# GUI tools (RViz2, rqt + standard plugins) and an editor
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-humble-rviz2 \
    ros-humble-rqt-common-plugins \
    nano \
    && rm -rf /var/lib/apt/lists/*

# Also expose the NVIDIA OpenGL driver so RViz2 renders on the GPU
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
