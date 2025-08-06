#!/bin/bash

set -e

# 脚本说明
echo "=========================================="
echo "STAMP Object Detection + Tracking Pipeline"
echo "=========================================="

# 检查参数
if [ $# -lt 1 ]; then
    echo "Usage: $0 <cuda_device> [work_dir] [dataset]"
    echo "Example: $0 0 v2v4real_tracking v2v4real"
    exit 1
fi

# 参数设置
cuda=$1
work_dir=${2:-"v2v4real_tracking"}
dataset=${3:-"v2v4real"}

# 追踪器配置
tracker_types=("kalman" "sort")
adapter_list=("convnext_crop_w_output_wholemap")
modality_list=("m2" "m4")

echo "CUDA Device: $cuda"
echo "Work Directory: $work_dir"
echo "Dataset: $dataset"
echo "Tracker Types: ${tracker_types[*]}"
echo "Modalities: ${modality_list[*]}"
echo "Adapters: ${adapter_list[*]}"
echo ""

# 创建工作目录
base_log_dir="opencood/logs/$work_dir"
mkdir -p "$base_log_dir"

echo "Step 1: Training Detection Models..."
echo "===================================="

# 训练协议模型
echo "Training protocol model..."
CUDA_VISIBLE_DEVICES=$cuda \
python opencood/tools/train.py \
    -y "opencood/logs/$work_dir/protocol/config.yaml" \
    --model_dir "opencood/logs/$work_dir/protocol" \
    > "opencood/logs/$work_dir/protocol/train.log" 2>&1

if [ $? -eq 0 ]; then
    echo "✓ Protocol model training completed"
else
    echo "✗ Protocol model training failed"
    exit 1
fi

# 训练本地模型
echo "Training local models..."
for modality in "${modality_list[@]}"; do
    echo "  Training modality: $modality"
    CUDA_VISIBLE_DEVICES=$cuda \
    python opencood/tools/train.py \
        -y "opencood/logs/$work_dir/local/$modality/config.yaml" \
        --model_dir "opencood/logs/$work_dir/local/$modality" \
        > "opencood/logs/$work_dir/local/$modality/train.log" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "  ✓ Modality $modality training completed"
    else
        echo "  ✗ Modality $modality training failed"
        exit 1
    fi
done

echo ""
echo "Step 2: Setting up Adapter Training..."
echo "====================================="

# 复制协议模型
source_dir="opencood/logs/$work_dir/protocol"
file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
if [ -z "$file" ]; then
    echo "✗ Best checkpoint of protocol not found"
    exit 1
fi

target_file_adapter="opencood/logs/$work_dir/local_adapter/protocol.pth"
mkdir -p "$(dirname "$target_file_adapter")"
cp "$file" "$target_file_adapter"
echo "✓ Protocol checkpoint copied: $file -> $target_file_adapter"

# 创建符号链接
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        mkdir -p "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}"
        ln -sf "$(pwd)/opencood/logs/$work_dir/local_adapter/protocol.pth" \
            "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/protocol.pth"
    done
done

# 复制本地模型
for modality in "${modality_list[@]}"; do
    source_dir="opencood/logs/$work_dir/local/$modality"
    file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
    if [ -z "$file" ]; then
        echo "✗ Best checkpoint of $modality not found"
        exit 1
    fi

    for adapter in "${adapter_list[@]}"; do
        target_file_adapter="opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/ego.pth"
        cp "$file" "$target_file_adapter"
        echo "✓ Local checkpoint copied: $file -> $target_file_adapter"
    done
done

# 训练适配器
echo "Training adapters..."
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        echo "  Training adapter: $adapter, modality: $modality"
        CUDA_VISIBLE_DEVICES=$cuda \
        python opencood/tools/train_adapter.py \
            -y "opencood/logs/$work_dir/local_adapter/$adapter/$modality/config.yaml" \
            --model_dir "opencood/logs/$work_dir/local_adapter/$adapter/$modality" \
            > "opencood/logs/$work_dir/local_adapter/$adapter/$modality/train.log" 2>&1
        
        if [ $? -eq 0 ]; then
            echo "  ✓ Adapter $adapter/$modality training completed"
        else
            echo "  ✗ Adapter $adapter/$modality training failed"
            exit 1
        fi
    done
done

echo ""
echo "Step 3: Merging Models..."
echo "========================="

# 合并模型
for adapter in "${adapter_list[@]}"; do
    echo "Merging models for adapter: $adapter"
    python opencood/tools/merge_model_w_adapter.py \
        --model_dir "opencood/logs/$work_dir" \
        --adapter_dir "$adapter"
    
    if [ $? -eq 0 ]; then
        echo "✓ Model merging completed for $adapter"
    else
        echo "✗ Model merging failed for $adapter"
        exit 1
    fi
done

echo ""
echo "Step 4: Running Detection + Tracking..."
echo "======================================"

# 对每个适配器和追踪器组合运行推理
for adapter in "${adapter_list[@]}"; do
    for tracker_type in "${tracker_types[@]}"; do
        echo "Running tracking with adapter: $adapter, tracker: $tracker_type"
        
        # 创建追踪结果目录
        tracking_dir="opencood/logs/$work_dir/tracking_results/$adapter/$tracker_type"
        mkdir -p "$tracking_dir"
        
        # 运行检测+追踪
        CUDA_VISIBLE_DEVICES=$cuda \
        python opencood/tools/inference_tracking.py \
            --model_dir "opencood/logs/$work_dir/final_infer/$adapter" \
            --fusion_method intermediate \
            --tracker_type "$tracker_type" \
            --save_vis \
            --save_npy \
            > "$tracking_dir/tracking.log" 2>&1
        
        if [ $? -eq 0 ]; then
            echo "✓ Tracking completed: $adapter + $tracker_type"
            
            # 移动结果到正确的目录
            if [ -d "opencood/logs/$work_dir/final_infer/$adapter/tracking_results" ]; then
                mv "opencood/logs/$work_dir/final_infer/$adapter/tracking_results"/* "$tracking_dir/"
                rmdir "opencood/logs/$work_dir/final_infer/$adapter/tracking_results"
            fi
        else
            echo "✗ Tracking failed: $adapter + $tracker_type"
        fi
    done
done

echo ""
echo "Step 5: Evaluating Tracking Results..."
echo "====================================="

# 评估追踪结果
for adapter in "${adapter_list[@]}"; do
    for tracker_type in "${tracker_types[@]}"; do
        tracking_dir="opencood/logs/$work_dir/tracking_results/$adapter/$tracker_type"
        
        if [ -d "$tracking_dir" ] && [ -n "$(ls -A $tracking_dir 2>/dev/null)" ]; then
            echo "Evaluating: $adapter + $tracker_type"
            
            python opencood/tools/evaluate_tracking.py \
                --tracking_results "$tracking_dir" \
                --gt_path "dataset/$dataset/test" \
                --save_metrics \
                > "$tracking_dir/evaluation.log" 2>&1
            
            if [ $? -eq 0 ]; then
                echo "✓ Evaluation completed: $adapter + $tracker_type"
            else
                echo "✗ Evaluation failed: $adapter + $tracker_type"
            fi
        else
            echo "⚠ No tracking results found for: $adapter + $tracker_type"
        fi
    done
done

echo ""
echo "Step 6: Generating Summary Report..."
echo "==================================="

# 生成追踪结果总结
summary_file="opencood/logs/$work_dir/tracking_summary.txt"
echo "STAMP Object Detection + Tracking Results Summary" > "$summary_file"
echo "=================================================" >> "$summary_file"
echo "Generated on: $(date)" >> "$summary_file"
echo "Work Directory: $work_dir" >> "$summary_file"
echo "Dataset: $dataset" >> "$summary_file"
echo "CUDA Device: $cuda" >> "$summary_file"
echo "" >> "$summary_file"

for adapter in "${adapter_list[@]}"; do
    echo "Adapter: $adapter" >> "$summary_file"
    echo "----------------" >> "$summary_file"
    
    for tracker_type in "${tracker_types[@]}"; do
        tracking_dir="opencood/logs/$work_dir/tracking_results/$adapter/$tracker_type"
        
        if [ -d "$tracking_dir" ]; then
            echo "  Tracker: $tracker_type" >> "$summary_file"
            
            # 统计追踪结果
            num_frames=$(find "$tracking_dir" -name "frame_*.npy" 2>/dev/null | wc -l)
            echo "    - Processed frames: $num_frames" >> "$summary_file"
            
            # 检查是否有动画文件
            if [ -f "$tracking_dir/tracking_animation.mp4" ]; then
                echo "    - Animation: ✓ Generated" >> "$summary_file"
            else
                echo "    - Animation: ✗ Not found" >> "$summary_file"
            fi
            
            # 检查评估指标
            if [ -f "$tracking_dir/metrics.yaml" ]; then
                echo "    - Metrics: ✓ Available" >> "$summary_file"
            else
                echo "    - Metrics: ✗ Not available" >> "$summary_file"
            fi
            
            echo "" >> "$summary_file"
        else
            echo "  Tracker: $tracker_type - ✗ No results" >> "$summary_file"
        fi
    done
    echo "" >> "$summary_file"
done

echo "✓ Summary report generated: $summary_file"

echo ""
echo "=========================================="
echo "STAMP Tracking Pipeline Completed!"
echo "=========================================="
echo "Results location: opencood/logs/$work_dir/tracking_results/"
echo "Summary report: $summary_file"
echo ""
echo "Available tracking combinations:"
for adapter in "${adapter_list[@]}"; do
    for tracker_type in "${tracker_types[@]}"; do
        tracking_dir="opencood/logs/$work_dir/tracking_results/$adapter/$tracker_type"
        if [ -d "$tracking_dir" ] && [ -n "$(ls -A $tracking_dir 2>/dev/null)" ]; then
            echo "  ✓ $adapter + $tracker_type"
        else
            echo "  ✗ $adapter + $tracker_type"
        fi
    done
done
echo ""
echo "To view tracking animations:"
echo "  ls opencood/logs/$work_dir/tracking_results/*/*/tracking_animation.mp4"
echo ""
echo "To view evaluation metrics:"
echo "  ls opencood/logs/$work_dir/tracking_results/*/*/metrics.yaml"
