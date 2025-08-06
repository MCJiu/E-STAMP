#!/bin/bash

set -e

work_dir=v2v4real/OURS_4Agents_Heter_Simple
adapter_list=("convnext_crop_w_output_wholemap")
modality_list=("m2" "m4")

# 检查并创建日志目录
# 检查并创建日志目录
if [ ! -d "opencood/logs" ]; then
    mkdir -p "opencood/logs"
fi

# 确保 v2v4real 下级目录存在
mkdir -p "opencood/logs/v2v4real"

# 创建 work_dir 的父目录，保证 cp 时保留子文件夹名称
mkdir -p "opencood/logs/$(dirname "$work_dir")"

# 复制配置文件到对应子目录
cp -r "opencood/hypes_yaml/v2v4real/MoreModality/OURS_4Agents_Heter_Simple" \
    "opencood/logs/v2v4real/"

# 训练 protocol 模型
CUDA_VISIBLE_DEVICES=0 python opencood/tools/train.py \
    -y "opencood/logs/$work_dir/protocol/config.yaml" \
    --model_dir "opencood/logs/$work_dir/protocol" \
    > "opencood/logs/$work_dir/protocol/train.log" 2>&1


# 训练 local 模型
for modality in "${modality_list[@]}"; do
    CUDA_VISIBLE_DEVICES=0 python opencood/tools/train.py \
        -y "opencood/logs/$work_dir/local/$modality/config.yaml" \
        --model_dir "opencood/logs/$work_dir/local/$modality" \
        > "opencood/logs/$work_dir/local/$modality/train.log" 2>&1
done

# 查找并复制 protocol 模型的最佳 checkpoint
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

# 为每个 adapter 和 modality 创建符号链接
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        mkdir -p "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}"
        ln -sf "$(pwd)/opencood/logs/$work_dir/local_adapter/protocol.pth" \
            "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/protocol.pth"
    done
done

# 复制 local 模型的最佳 checkpoint
for modality in "${modality_list[@]}"; do
    source_dir="opencood/logs/$work_dir/local/$modality"
    
    file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
    if [ -z "$file" ]; then
        echo "Best checkpoint of $modality not found. Make sure training the $modality model first."
        exit 1
    fi

    for adapter in "${adapter_list[@]}"; do
        target_file_adapter="opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/ego.pth"
        cp "$file" "$target_file_adapter"
        echo "$file has been copied and renamed to $target_file_adapter"
        
        target_dir_single_eval="opencood/logs/$work_dir/single_eval/${modality}/"
        mkdir -p "$target_dir_single_eval"
        cp "$file" "${target_dir_single_eval}net_epoch_bestval.pth"
        echo "$file has been copied to $target_dir_single_eval"
    done
done


# 训练 adapter
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        CUDA_VISIBLE_DEVICES=0 \
        python opencood/tools/train_adapter.py \
            -y "opencood/logs/$work_dir/local_adapter/$adapter/$modality/config.yaml" \
            --model_dir "opencood/logs/$work_dir/local_adapter/$adapter/$modality" \
            > "opencood/logs/$work_dir/local_adapter/$adapter/$modality/train.log" 2>&1
    done
done

# 合并模型并运行推理
for adapter in "${adapter_list[@]}"; do
    python opencood/tools/merge_model_w_adapter.py \
        --model_dir "opencood/logs/$work_dir" \
        --adapter_dir "$adapter"
    CUDA_VISIBLE_DEVICES=0 \
    python opencood/tools/inference_heter_task.py \
        --model_dir "opencood/logs/$work_dir/final_infer/$adapter" \
        --fusion_method intermediate \
        > "opencood/logs/$work_dir/final_infer/$adapter/inference.log" 2>&1 &
done

# 对单模型进行推理
for modality in "${modality_list[@]}"; do
    CUDA_VISIBLE_DEVICES=0 \
    python opencood/tools/inference_heter_task.py \
        --model_dir "opencood/logs/$work_dir/single_eval/$modality" \
        --fusion_method intermediate \
        > "opencood/logs/$work_dir/single_eval/$modality/inference.log" 2>&1 &
done

wait
echo "All background jobs have finished."