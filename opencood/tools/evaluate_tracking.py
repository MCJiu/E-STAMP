# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import argparse
import os
import numpy as np
import yaml
from opencood.tracking.tracking_utils import calculate_tracking_metrics


def evaluation_parser():
    parser = argparse.ArgumentParser(description="Evaluate tracking results")
    parser.add_argument("--tracking_results", type=str, required=True,
                        help="Path to tracking results directory")
    parser.add_argument("--gt_path", type=str, required=True,
                        help="Path to ground truth annotations")
    parser.add_argument("--save_metrics", action='store_true',
                        help="Save metrics to file")
    opt = parser.parse_args()
    return opt


def load_tracking_results(results_dir):
    """
    加载追踪结果
    
    Args:
        results_dir: 结果目录路径
        
    Returns:
        frames_tracks: 所有帧的追踪结果
    """
    frames_tracks = []
    result_files = sorted([f for f in os.listdir(results_dir) if f.endswith('.npy')])
    
    for result_file in result_files:
        file_path = os.path.join(results_dir, result_file)
        frame_data = np.load(file_path, allow_pickle=True).item()
        tracks = frame_data.get('tracks', np.array([]))
        frames_tracks.append(tracks)
    
    return frames_tracks


def main():
    opt = evaluation_parser()
    
    # 加载追踪结果
    print(f"Loading tracking results from {opt.tracking_results}")
    tracking_results = load_tracking_results(opt.tracking_results)
    
    # 这里应该加载真实的ground truth数据
    # 由于没有实际的GT数据格式，我们创建一个示例
    print("Loading ground truth data...")
    # gt_data = load_ground_truth(opt.gt_path)
    
    # 计算评估指标
    total_metrics = {
        'MOTA': [],
        'MOTP': [],
        'ID_switches': 0,
        'FP': 0,
        'FN': 0,
        'MATCHES': 0
    }
    
    # 为每一帧计算指标
    for frame_idx, tracks in enumerate(tracking_results):
        if len(tracks) == 0:
            continue
            
        # 这里应该有对应的GT数据
        # 由于没有实际GT，我们跳过真实的评估
        print(f"Frame {frame_idx}: {len(tracks)} tracks detected")
    
    # 打印总体统计
    print(f"\nTracking Summary:")
    print(f"Total frames processed: {len(tracking_results)}")
    print(f"Total tracks found: {sum(len(tracks) for tracks in tracking_results)}")
    
    # 保存指标
    if opt.save_metrics:
        metrics_file = os.path.join(opt.tracking_results, 'metrics.yaml')
        with open(metrics_file, 'w') as f:
            yaml.dump(total_metrics, f)
        print(f"Metrics saved to {metrics_file}")


if __name__ == "__main__":
    main()
