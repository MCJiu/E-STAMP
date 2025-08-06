# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import argparse
import os
import time
import torch
import numpy as np
import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils, inference_utils
from opencood.data_utils.datasets import build_dataset
from opencood.utils.common_utils import torch_tensor_to_numpy
from opencood.tracking.tracking_system import TrackingSystem


def tracking_parser():
    parser = argparse.ArgumentParser(description="Inference with tracking")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Continued training path")
    parser.add_argument("--fusion_method", type=str, default="intermediate",
                        help="late, early or intermediate")
    parser.add_argument("--save_vis", action='store_true',
                        help="Save visualization result")
    parser.add_argument("--save_npy", action='store_true',
                        help="Save detection and tracking results in npy format")
    parser.add_argument("--tracker_type", type=str, default="kalman",
                        help="Type of tracker: kalman or sort")
    opt = parser.parse_args()
    return opt


def main():
    opt = tracking_parser()
    assert os.path.exists(opt.model_dir), f"Model directory {opt.model_dir} does not exist"
    
    # 加载配置文件
    model_dir = opt.model_dir
    hypes_yaml = os.path.join(model_dir, 'config.yaml')
    hypes = yaml_utils.load_yaml(hypes_yaml, opt)
    
    # 设置默认的追踪器配置
    tracker_cfg = {
        'type': opt.tracker_type,
        'args': {
            'max_age': 3,
            'min_hits': 3,
            'iou_threshold': 0.3 if opt.tracker_type == 'sort' else None,
            'dist_threshold': 2.0 if opt.tracker_type == 'kalman' else None
        }
    }
    
    # 创建数据集
    print(f"Building dataset for tracking...")
    opencood_dataset = build_dataset(hypes, visualize=True, train=False)
    data_loader = torch.utils.data.DataLoader(
        opencood_dataset,
        batch_size=1,
        num_workers=4,
        collate_fn=opencood_dataset.collate_batch_test,
        shuffle=False,
        pin_memory=False,
        drop_last=False
    )
    
    # 创建模型
    print(f"Creating model...")
    model = train_utils.create_model(hypes)
    # 加载预训练权重
    checkpoints = torch.load(os.path.join(model_dir, 'net_epoch_bestval_at1.pth'),
                            map_location='cpu')
    model.load_state_dict(checkpoints, strict=False)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    # 创建保存目录
    save_path = os.path.join(model_dir, 'tracking_results')
    os.makedirs(save_path, exist_ok=True)
    
    # 创建追踪系统
    tracking_system = TrackingSystem(tracker_cfg, save_path)
    
    # 推理和追踪
    model.eval()
    with torch.no_grad():
        for i, batch_data in enumerate(data_loader):
            print(f"Processing frame {i+1}/{len(data_loader)}")
            
            # 数据预处理
            batch_data = train_utils.to_device(batch_data, device)
            
            # 模型推理
            if opt.fusion_method == 'late':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    inference_utils.inference_late_fusion(batch_data, model, opencood_dataset)
            elif opt.fusion_method == 'early':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    inference_utils.inference_early_fusion(batch_data, model, opencood_dataset)
            elif opt.fusion_method == 'intermediate':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    inference_utils.inference_intermediate_fusion(batch_data, model, opencood_dataset)
            else:
                raise NotImplementedError(f"Fusion method {opt.fusion_method} not implemented")
            
            # 将预测框转换为numpy数组
            pred_box_np = torch_tensor_to_numpy(pred_box_tensor)
            
            # 组装检测结果 [x, y, z, l, w, h, theta, score]
            if len(pred_box_np) > 0:
                detections = np.column_stack((pred_box_np, torch_tensor_to_numpy(pred_score)))
            else:
                detections = np.zeros((0, 8))
            
            # 更新追踪器
            tracks = tracking_system.update(detections)
            
            # 可视化
            tracking_system.visualize_current_frame()
            
            # 保存结果
            if opt.save_npy:
                frame_result = {
                    'detections': detections,
                    'tracks': tracks
                }
                np.save(os.path.join(save_path, f"frame_{i:04d}.npy"), frame_result)
        
        # 保存追踪动画
        if opt.save_vis:
            tracking_system.save_animation()
    
    print(f"Tracking completed. Results saved to {save_path}")


if __name__ == "__main__":
    main()
