#!/bin/bash

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/home/zheng/zheng/miniconda3/envs/rosie_reproduce_311/lib:$LD_LIBRARY_PATH

# 激活conda环境
source /home/zheng/zheng/miniconda3/etc/profile.d/conda.sh
conda activate rosie_reproduce_311

# 设置路径
MODEL_PATH="/home/zheng/zheng/rosie_reproduce/roise/runs/best_model.pth"
TEST_DATA="/home/zheng/zheng/rosie_reproduce/roise/splits/test.parquet"

echo "🚀 开始测试集评估"
echo "📁 模型路径: $MODEL_PATH"
echo "📊 测试数据: $TEST_DATA"
echo ""

# 检查文件是否存在
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ 模型文件不存在: $MODEL_PATH"
    exit 1
fi

if [ ! -f "$TEST_DATA" ]; then
    echo "❌ 测试数据文件不存在: $TEST_DATA"
    exit 1
fi

python evaluate_test.py \
    --model-path "$MODEL_PATH" \
    --data-file "$TEST_DATA" \
    --target-biomarkers CD3 \
    --batch-size 32 \
    --patch-size 128

echo ""
echo "🎉 评估完成！"
