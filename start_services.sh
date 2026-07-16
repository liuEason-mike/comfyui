#!/bin/bash
export CUDA_VISIBLE_DEVICES=""
export ENABLE_TORCH_COMPILE=0
export PYTHONPATH=/data/ComfyUI
export OUTPUT_PATH=/data/ComfyUI/output
export MILVUS_HOST="192.168.1.14"
export MILVUS_PORT="19530"
export TEST=1
export DEBUG=1
export DEVICE=CPU

python run_grpc.py --cpu
#python run_grpc.py

