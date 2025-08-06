#!/bin/bash

set -e

# 1. 修改为V2V4Real相关配置
work_dir=v2v4real/OURS_4Agents_Heter_Simple
adapter_list=("convnext_crop_w_output_wholemap")  # V2V4Real使用的适配器
modality_list=("m2" "m4")  # V2V4Real使用的模态

# 2. 修改路径，使用相对路径而不是绝对路径
mkdir -p "opencood/logs/$work_dir"
cp -r "opencood/hypes_yaml/v2v4real/MoreModality/OURS_4Agents_Heter_Simple" "opencood/logs/v2v4real"

# 3. 使用单GPU训练协议模型
CUDA_VISIBLE_DEVICES=0 \
python opencood/tools/train.py \
    -y None \
    --model_dir "opencood/logs/$work_dir/protocol" \
    > "opencood/logs/$work_dir/protocol/train.log" 2>&1

# 4. 使用单GPU训练各模态模型
for modality in "${modality_list[@]}"; do
    CUDA_VISIBLE_DEVICES=0 \
    python opencood/tools/train.py \
        -y None \
        --model_dir "opencood/logs/$work_dir/local/$modality" \
        > "opencood/logs/$work_dir/local/$modality/train.log" 2>&1
done

# 5. 复制和链接检查点文件
source_dir="opencood/logs/$work_dir/protocol"
file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
if [ -z "$file" ]; then
  echo "Best checkpoint of protocol not found. Make sure training the protocol model first."
  exit 1
fi

# 创建必要的目录
mkdir -p "opencood/logs/$work_dir/local_adapter"
mkdir -p "opencood/logs/$work_dir/single_eval/protocol"

target_file_adapter="opencood/logs/$work_dir/local_adapter/protocol.pth"
cp "$file" "$target_file_adapter"
echo "$file has been copied and renamed to $target_file_adapter"

target_file_single_eval="opencood/logs/$work_dir/single_eval/protocol"
cp "$file" "$target_file_single_eval"
echo "$file has been copied and renamed to $target_file_single_eval"

# 6. 为每个适配器和模态创建目录和符号链接
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        mkdir -p "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}"
        # 使用相对路径创建符号链接
        ln -sf "../../../../local_adapter/protocol.pth" \
            "opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/protocol.pth"
    done
done

# 7. 复制模态检查点文件
for modality in "${modality_list[@]}"; do
    source_dir="opencood/logs/$work_dir/local/$modality"
    
    file=$(find "$source_dir" -type f -name "net_epoch_bestval_at*.pth" | head -n 1)
    if [ -z "$file" ]; then
        echo "Best checkpoint of $modality not found. Make sure training the $modality model first."
        exit 1
    fi

    mkdir -p "opencood/logs/$work_dir/single_eval/${modality}"
    
    for adapter in "${adapter_list[@]}"; do
        target_file_adapter="opencood/logs/$work_dir/local_adapter/${adapter}/${modality}/ego.pth"
        cp "$file" "$target_file_adapter"
        echo "$file has been copied and renamed to $target_file_adapter"
        
        target_file_single_eval="opencood/logs/$work_dir/single_eval/${modality}/"
        cp "$file" "$target_file_single_eval"
        echo "$file has been copied and renamed to $target_file_single_eval"
    done
done

# 8. 训练适配器
for adapter in "${adapter_list[@]}"; do
    for modality in "${modality_list[@]}"; do
        CUDA_VISIBLE_DEVICES=0 \
        python opencood/tools/train_adapter.py \
            -y None \
            --model_dir "opencood/logs/$work_dir/local_adapter/$adapter/$modality" \
            > "opencood/logs/$work_dir/local_adapter/$adapter/$modality/train.log" 2>&1
    done
done

# 9. 合并模型并进行推理（顺序执行）
for adapter in "${adapter_list[@]}"; do
    python opencood/tools/merge_model_w_adapter.py \
        --model_dir "opencood/logs/$work_dir" \
        --adapter_dir $adapter
    
    CUDA_VISIBLE_DEVICES=0 \
    python opencood/tools/inference_heter_task.py \
        --model_dir "opencood/logs/$work_dir/final_infer/$adapter" \
        --fusion_method intermediate \
        > "opencood/logs/$work_dir/final_infer/$adapter/inference.log" 2>&1
done

# 10. 单模态评估
for modality in "${modality_list[@]}"; do
    CUDA_VISIBLE_DEVICES=0 \
    python opencood/tools/inference_heter_task.py \
        --model_dir "opencood/logs/$work_dir/single_eval/$modality" \
        --fusion_method intermediate \
        > "opencood/logs/$work_dir/single_eval/$modality/inference.log" 2>&1
done
