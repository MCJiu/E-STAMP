# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.cm as cm


def visualize_tracking_results(tracks, ax=None, color_by_id=True):
    """
    可视化追踪结果
    
    Args:
        tracks: 追踪结果，格式为numpy数组，每行为 [id, x, y, z, l, w, h, theta, score]
        ax: matplotlib轴对象，如果为None则创建新的
        color_by_id: 是否根据ID着色
        
    Returns:
        ax: matplotlib轴对象
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Object Tracking Visualization (BEV)')
        ax.grid(True)
    
    # 清除之前的内容
    for artist in ax.get_children():
        if isinstance(artist, Rectangle):
            artist.remove()
    
    # 获取颜色映射
    cmap = cm.get_cmap('tab20', max(10, len(tracks)))
    
    # 绘制每个轨迹
    for track in tracks:
        track_id = int(track[0])
        x, y, z = track[1:4]
        l, w, h = track[4:7]
        theta = track[7]
        
        # 计算边界框的角点
        # 简化: 忽略旋转，绘制轴对齐的矩形
        color = cmap(track_id % max(10, len(tracks))) if color_by_id else 'blue'
        
        # 创建矩形
        rect = Rectangle((x - l/2, y - w/2), l, w, 
                         angle=np.degrees(theta), 
                         linewidth=1.5, 
                         edgecolor=color, 
                         facecolor='none',
                         alpha=0.7)
        ax.add_patch(rect)
        
        # 添加ID标签
        ax.text(x, y, f'ID:{track_id}', color=color, fontsize=8, 
                ha='center', va='center', weight='bold')
    
    plt.draw()
    return ax


def calculate_tracking_metrics(gt_tracks, pred_tracks, iou_threshold=0.5):
    """
    计算追踪评估指标，包括MOTA, MOTP, ID switches等
    
    Args:
        gt_tracks: 真实轨迹
        pred_tracks: 预测轨迹
        iou_threshold: IOU匹配阈值
        
    Returns:
        metrics: 包含各种评估指标的字典
    """
    # 这里实现简化版的指标计算
    # 实际应用中应该使用mot_metrics等库进行更完整的评估
    
    metrics = {
        'MOTA': 0.0,
        'MOTP': 0.0,
        'ID_switches': 0,
        'FP': 0,
        'FN': 0,
        'MATCHES': 0
    }
    
    # 简单计算匹配数、错误数等
    if len(gt_tracks) > 0 and len(pred_tracks) > 0:
        metrics['MATCHES'] = min(len(gt_tracks), len(pred_tracks))
        metrics['FP'] = max(0, len(pred_tracks) - len(gt_tracks))
        metrics['FN'] = max(0, len(gt_tracks) - len(pred_tracks))
        
        # 简化的MOTA计算
        total_objects = len(gt_tracks)
        if total_objects > 0:
            metrics['MOTA'] = max(0, 1.0 - (metrics['FN'] + metrics['FP']) / total_objects)
    
    return metrics
