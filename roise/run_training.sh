#!/bin/bash

# Initialize conda
eval "$(conda shell.bash hook)"

# Activate environment
conda activate rosie_reproduce_311

# 设置库路径以解决GLIBCXX问题
export LD_LIBRARY_PATH=/home/zheng/zheng/miniconda3/envs/rosie_reproduce_311/lib:$LD_LIBRARY_PATH

cd /home/zheng/zheng/rosie_reproduce/roise

DATASET_FILE="/home/zheng/zheng/rosie_reproduce/roise/datalabel_generator/tma_data_ori.parquet"
SPLITS_DIR="/home/zheng/zheng/rosie_reproduce/roise/splits"
PROJECT_ROOT="/home/zheng/zheng/rosie_reproduce/roise"

# python datalabel_generator/generate_splits.py \
#     --data-file "/home/zheng/zheng/rosie_reproduce/roise/datalabel_generator/tma_data_ori.parquet" \
#     --split-ratios 0.8 0.1 0.1 \
#     --split-seed 42 \
#     --max-samples 100000 \
#     --shuffle \
#     --output-dir "/home/zheng/zheng/rosie_reproduce/roise/splits" \
#     --output-format parquet

python train.py \
    --root "$PROJECT_ROOT" \
    --data-file "$DATASET_FILE" \
    --target-biomarkers CD3 \
    --batch-size 128 \
    --lr 1e-4 \
    --eval-interval 1000 \
    --patience 5000 \
    --num-workers 32 \
    --patch-size 128 \
    --use-zarr \
    --zarr-marker HE \
    --splits-dir "$SPLITS_DIR"