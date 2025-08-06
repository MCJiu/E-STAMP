#!/bin/bash

set -e

# 脚本说明
echo "======================================"
echo "STAMP Object Tracking Inference Only"
echo "======================================"

# 检查参数
if [ $# -lt 2 ]; then
    echo "Usage: $0 <cuda_device> <model_dir> [tracker_type] [fusion_method]"
    echo "Example: $0 0 opencood/logs/v2v4real/final_infer/convnext kalman intermediate"
    echo ""
    echo "Available tracker types: kalman, sort"
    echo "Available fusion methods: late, early, intermediate"
    exit 1
fi

# 参数设置
cuda=$1
model_dir=$2
tracker_type=${3:-"kalman"}
fusion_method=${4:-"intermediate"}

echo "CUDA Device: $cuda"
echo "Model Directory: $model_dir"
echo "Tracker Type: $tracker_type"
echo "Fusion Method: $fusion_method"
echo ""

# 检查模型目录是否存在
if [ ! -d "$model_dir" ]; then
    echo "✗ Model directory not found: $model_dir"
    exit 1
fi

# 检查模型文件是否存在
model_file="$model_dir/net_epoch_bestval_at*.pth"
if ! ls $model_file 1> /dev/null 2>&1; then
    echo "✗ Model checkpoint not found in: $model_dir"
    echo "  Looking for: net_epoch_bestval_at*.pth"
    exit 1
fi

# 创建结果目录
result_dir="$model_dir/tracking_results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$result_dir"

echo "Results will be saved to: $result_dir"
echo ""

echo "Step 1: Running Object Detection + Tracking..."
echo "=============================================="

# 运行检测+追踪
CUDA_VISIBLE_DEVICES=$cuda \
python opencood/tools/inference_tracking.py \
    --model_dir "$model_dir" \
    --fusion_method "$fusion_method" \
    --tracker_type "$tracker_type" \
    --save_vis \
    --save_npy

if [ $? -eq 0 ]; then
    echo "✓ Tracking inference completed successfully"
    
    # 移动结果文件
    if [ -d "$model_dir/tracking_results" ]; then
        mv "$model_dir/tracking_results"/* "$result_dir/"
        rmdir "$model_dir/tracking_results"
        echo "✓ Results moved to: $result_dir"
    fi
else
    echo "✗ Tracking inference failed"
    exit 1
fi

echo ""
echo "Step 2: Evaluating Tracking Results..."
echo "====================================="

# 评估追踪结果（如果有ground truth数据）
if [ -d "dataset/V2V4Real/test" ]; then
    echo "Found V2V4Real test dataset, running evaluation..."
    
    python opencood/tools/evaluate_tracking.py \
        --tracking_results "$result_dir" \
        --gt_path "dataset/V2V4Real/test" \
        --save_metrics
    
    if [ $? -eq 0 ]; then
        echo "✓ Evaluation completed"
    else
        echo "⚠ Evaluation completed with warnings"
    fi
else
    echo "⚠ No ground truth dataset found, skipping evaluation"
fi

echo ""
echo "Step 3: Generating Summary..."
echo "============================"

# 统计结果
num_frames=$(find "$result_dir" -name "frame_*.npy" 2>/dev/null | wc -l)
echo "Processed frames: $num_frames"

if [ -f "$result_dir/tracking_animation.mp4" ]; then
    echo "Animation file: ✓ Generated"
    animation_size=$(du -h "$result_dir/tracking_animation.mp4" | cut -f1)
    echo "Animation size: $animation_size"
else
    echo "Animation file: ✗ Not found"
fi

if [ -f "$result_dir/metrics.yaml" ]; then
    echo "Evaluation metrics: ✓ Available"
    echo "Metrics file: $result_dir/metrics.yaml"
else
    echo "Evaluation metrics: ✗ Not available"
fi

# 生成简单的文本报告
report_file="$result_dir/tracking_report.txt"
echo "STAMP Object Tracking Report" > "$report_file"
echo "============================" >> "$report_file"
echo "Generated on: $(date)" >> "$report_file"
echo "Model Directory: $model_dir" >> "$report_file"
echo "Tracker Type: $tracker_type" >> "$report_file"
echo "Fusion Method: $fusion_method" >> "$report_file"
echo "CUDA Device: $cuda" >> "$report_file"
echo "" >> "$report_file"
echo "Results:" >> "$report_file"
echo "  - Processed frames: $num_frames" >> "$report_file"
echo "  - Results directory: $result_dir" >> "$report_file"

if [ -f "$result_dir/tracking_animation.mp4" ]; then
    echo "  - Animation: Available ($animation_size)" >> "$report_file"
else
    echo "  - Animation: Not generated" >> "$report_file"
fi

if [ -f "$result_dir/metrics.yaml" ]; then
    echo "  - Evaluation metrics: Available" >> "$report_file"
else
    echo "  - Evaluation metrics: Not available" >> "$report_file"
fi

echo ""
echo "======================================"
echo "STAMP Object Tracking Completed!"
echo "======================================"
echo ""
echo "Results Summary:"
echo "  - Tracker: $tracker_type"
echo "  - Fusion: $fusion_method"
echo "  - Frames: $num_frames"
echo "  - Location: $result_dir"
echo ""

if [ -f "$result_dir/tracking_animation.mp4" ]; then
    echo "To view the tracking animation:"
    echo "  mpv $result_dir/tracking_animation.mp4"
    echo "  # or"
    echo "  vlc $result_dir/tracking_animation.mp4"
    echo ""
fi

if [ -f "$result_dir/metrics.yaml" ]; then
    echo "To view evaluation metrics:"
    echo "  cat $result_dir/metrics.yaml"
    echo ""
fi

echo "To analyze frame-by-frame results:"
echo "  python -c \"import numpy as np; data=np.load('$result_dir/frame_0000.npy', allow_pickle=True).item(); print(data.keys())\""
echo ""

echo "Report saved to: $report_file"
