#!/bin/bash

set -e

# Enhanced STAMP training script with Smart Collaboration and Adaptive Protocol Selection
work_dir=v2v4real/OURS_4Agents_Enhanced
adapter_list=("convnext_crop_w_output_wholemap")
modality_list=("m2" "m4")

# 增强功能配置
enable_smart_collaboration=true
enable_adaptive_protocol=true
collaboration_threshold=0.7
protocol_switch_threshold=0.1
capacity_metrics="entropy,mutual_info,feature_diversity"
capacity_weights="0.3,0.3,0.4"

echo "=== Enhanced STAMP Training with Smart Collaboration and Adaptive Protocol Selection ==="
echo "Work Directory: $work_dir"
echo "Smart Collaboration: $enable_smart_collaboration"
echo "Adaptive Protocol: $enable_adaptive_protocol"

# 检查并创建日志目录
if [ ! -d "opencood/logs" ]; then
    mkdir -p "opencood/logs"
fi

# 确保 v2v4real 下级目录存在
mkdir -p "opencood/logs/v2v4real"

# 创建增强配置目录
mkdir -p "opencood/logs/$(dirname "$work_dir")"

# 复制并修改配置文件以启用增强功能
echo "Preparing enhanced configuration files..."
cp -r "opencood/hypes_yaml/v2v4real/MoreModality/OURS_4Agents_Heter_Simple" \
    "opencood/logs/v2v4real/OURS_4Agents_Enhanced"

# 修改配置文件以启用增强功能
find "opencood/logs/$work_dir" -name "config.yaml" -type f | while read -r config_file; do
    if [[ -f "$config_file" ]]; then
        # 在配置文件中添加增强功能参数
        cat >> "$config_file" << EOF

# Enhanced STAMP Configuration
enhancement:
  enable_smart_collaboration: ${enable_smart_collaboration}
  enable_adaptive_protocol: ${enable_adaptive_protocol}
  collaboration_threshold: ${collaboration_threshold}
  protocol_switch_threshold: ${protocol_switch_threshold}
  capacity_metrics: ["entropy", "mutual_info", "feature_diversity"]
  capacity_weights: {"entropy": 0.3, "mutual_info": 0.3, "feature_diversity": 0.4}
  min_partners: 1
  max_partners: 3
  performance_history_size: 10
  capacity_history_size: 20
  min_frames_before_switch: 10
EOF
        echo "Enhanced configuration added to $config_file"
    fi
done

# 第一阶段：训练协议模型（启用增强功能）
echo "=== Phase 1: Training Protocol Model with Enhancement ==="
CUDA_VISIBLE_DEVICES=0 python opencood/tools/train.py \
    -y "opencood/logs/$work_dir/protocol/config.yaml" \
    --model_dir "opencood/logs/$work_dir/protocol" \
    --enable_smart_collaboration $enable_smart_collaboration \
    --enable_adaptive_protocol $enable_adaptive_protocol \
    --collaboration_threshold $collaboration_threshold \
    --protocol_switch_threshold $protocol_switch_threshold \
    > "opencood/logs/$work_dir/protocol/train_enhanced.log" 2>&1

echo "Protocol model training completed."

# 第二阶段：训练本地模型（启用协作选择）
echo "=== Phase 2: Training Local Models with Smart Collaboration ==="
for modality in "${modality_list[@]}"; do
    echo "Training local model for modality: $modality"
    CUDA_VISIBLE_DEVICES=0 python opencood/tools/train.py \
        -y "opencood/logs/$work_dir/local/$modality/config.yaml" \
        --model_dir "opencood/logs/$work_dir/local/$modality" \
        --enable_smart_collaboration $enable_smart_collaboration \
        --collaboration_threshold $collaboration_threshold \
        > "opencood/logs/$work_dir/local/$modality/train_enhanced.log" 2>&1 &
done

# 等待所有本地模型训练完成
wait

echo "Local models training completed."

# 查找并复制 protocol 模型的最佳 checkpoint
echo "=== Phase 3: Copying Protocol Model Checkpoint ==="
source_dir="opencood/logs/$work_dir/protocol"
file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
if [ -z "$file" ]; then
  echo "Best checkpoint of protocol not found. Make sure training the protocol model first."
  exit 1
fi

target_file_adapter="opencood/logs/$work_dir/local_adapter/protocol.pth"
mkdir -p "$(dirname "$target_file_adapter")"
cp "$file" "$target_file_adapter"
echo "$file has been copied and renamed to $target_file_adapter"

target_file_single_eval="opencood/logs/$work_dir/single_eval/protocol"
mkdir -p "$(dirname "$target_file_single_eval")"
cp "$file" "$target_file_single_eval"
echo "$file has been copied and renamed to $target_file_single_eval"

# 第四阶段：训练适配器（启用所有增强功能）
echo "=== Phase 4: Training Adapters with Full Enhancement ==="
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        mkdir -p "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}"
        
        echo "Training adapter for $adapter/$modality with enhancement"
        CUDA_VISIBLE_DEVICES=0 python opencood/tools/train.py \
            -y "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/config.yaml" \
            --model_dir "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}" \
            --enable_smart_collaboration $enable_smart_collaboration \
            --enable_adaptive_protocol $enable_adaptive_protocol \
            --collaboration_threshold $collaboration_threshold \
            --protocol_switch_threshold $protocol_switch_threshold \
            --stage "train_adapter" \
            > "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/train_enhanced.log" 2>&1 &
    done
done

# 等待所有适配器训练完成
wait

echo "Adapter training completed."

# 复制本地模型的最佳 checkpoint
echo "=== Phase 5: Copying Local Model Checkpoints ==="
for modality in "${modality_list[@]}"; do
    source_dir_local="opencood/logs/$work_dir/local/$modality"
    file_local=$(find "$source_dir_local" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
    
    if [ -n "$file_local" ]; then
        for adapter in "${adapter_list[@]}"; do
            target_file_local="opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/local.pth"
            mkdir -p "$(dirname "$target_file_local")"
            cp "$file_local" "$target_file_local"
            echo "Local model $file_local copied to $target_file_local"
        done
    else
        echo "Warning: Best checkpoint for local $modality not found"
    fi
done

# 生成增强功能统计报告
echo "=== Phase 6: Generating Enhancement Statistics ==="
python - << EOF
import sys
sys.path.append('.')
import yaml
import json
from datetime import datetime

# 创建增强功能统计报告
stats = {
    'training_completed': str(datetime.now()),
    'work_directory': '$work_dir',
    'enhancement_config': {
        'smart_collaboration_enabled': $enable_smart_collaboration,
        'adaptive_protocol_enabled': $enable_adaptive_protocol,
        'collaboration_threshold': $collaboration_threshold,
        'protocol_switch_threshold': $protocol_switch_threshold,
        'capacity_metrics': '$capacity_metrics'.split(','),
        'capacity_weights': '$capacity_weights'
    },
    'training_phases': [
        'Protocol model training with enhancement',
        'Local models training with smart collaboration',
        'Protocol checkpoint preparation',
        'Adapter training with full enhancement',
        'Local model checkpoint preparation'
    ],
    'modalities_trained': '${modality_list[@]}'.split(),
    'adapters_trained': '${adapter_list[@]}'.split()
}

# 保存统计报告
stats_file = 'opencood/logs/$work_dir/enhancement_training_stats.yaml'
with open(stats_file, 'w') as f:
    yaml.dump(stats, f, default_flow_style=False)

print(f"Enhancement training statistics saved to {stats_file}")
print("\n=== Enhancement Training Summary ===")
print(f"Work Directory: $work_dir")
print(f"Smart Collaboration: $enable_smart_collaboration")
print(f"Adaptive Protocol: $enable_adaptive_protocol")
print(f"Modalities: ${modality_list[@]}")
print(f"Adapters: ${adapter_list[@]}")
print("All training phases completed successfully!")
EOF

echo ""
echo "=== Enhanced STAMP Training Completed Successfully! ==="
echo ""
echo "Key features enabled:"
echo "  ✓ Smart Collaboration Selection"
echo "  ✓ Information Capacity-Guided Protocol Selection"
echo "  ✓ Adaptive Multi-Agent Cooperation"
echo ""
echo "Next steps:"
echo "  1. Run inference: bash bash_files/run_tracking_inference_enhanced.sh"
echo "  2. Evaluate performance: python opencood/tools/evaluate_enhanced.py"
echo "  3. View statistics: cat opencood/logs/$work_dir/enhancement_training_stats.yaml"
echo ""
