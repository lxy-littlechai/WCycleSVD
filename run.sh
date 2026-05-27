#!/bin/bash

# 激活 conda 环境
# source ~/miniconda3/etc/profile.d/conda.sh  # 根据您的 conda 安装路径调整
# conda activate your_environment_name

# 设置 CUDA 路径
CUDA_PATH=/home/luanxinya/large/env/GPU/cuda-11.6
CONDA_LIB=$CONDA_PREFIX/lib

# 使用完整路径和环境变量执行 ncu --metrics sm__warps_active.avg.pct_of_peak_sustained_active
sudo env PATH=$CUDA_PATH/bin:$PATH \
         LD_LIBRARY_PATH=$CONDA_LIB:$CUDA_PATH/lib64:$LD_LIBRARY_PATH \
         $CUDA_PATH/bin/ncu --metrics sm__utilization -f -o test256-1 ./test 11 1 256