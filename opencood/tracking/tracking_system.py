# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import numpy as np
import os
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from opencood.tracking.tracker_factory import create_tracker
from opencood.tracking.tracking_utils import visualize_tracking_results


class TrackingSystem:
    """
    3D目标追踪系统，将目标检测结果转换为连续轨迹
    """
    def __init__(self, tracker_cfg, save_path=None):
        """
        初始化追踪系统
        
        Args:
            tracker_cfg: 追踪器配置
            save_path: 结果保存路径
        """
        self.tracker = create_tracker(tracker_cfg)
        self.save_path = save_path
        self.frame_count = 0
        self.tracks_history = []  # 用于存储历史轨迹
        
        # 创建可视化窗口
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.ax.set_xlim(-50, 50)
        self.ax.set_ylim(-50, 50)
        self.ax.set_aspect('equal')
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('Object Tracking Visualization (BEV)')
        self.ax.grid(True)
        
    def update(self, detections):
        """
        处理新的检测结果
        
        Args:
            detections: 检测结果，格式为numpy数组 [x, y, z, l, w, h, theta, score, ...]
            
        Returns:
            tracks: 追踪结果，格式为numpy数组 [id, x, y, z, l, w, h, theta, score, ...]
        """
        # 更新追踪器
        tracks = self.tracker.update(detections)
        
        # 保存历史轨迹
        self.tracks_history.append(tracks)
        self.frame_count += 1
        
        return tracks
        
    def visualize_current_frame(self):
        """
        可视化当前帧的追踪结果
        """
        if len(self.tracks_history) == 0:
            return
            
        # 获取最新的轨迹
        tracks = self.tracks_history[-1]
        
        # 可视化
        self.ax = visualize_tracking_results(tracks, self.ax)
        plt.pause(0.01)
        
    def save_animation(self, filename=None, fps=10):
        """
        将追踪结果保存为动画
        
        Args:
            filename: 保存文件名
            fps: 每秒帧数
        """
        if len(self.tracks_history) == 0:
            return
            
        if filename is None and self.save_path is not None:
            filename = os.path.join(self.save_path, 'tracking_animation.mp4')
        elif filename is None:
            filename = 'tracking_animation.mp4'
            
        # 创建新的图形
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.set_xlim(-50, 50)
        ax.set_ylim(-50, 50)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title('Object Tracking Animation (BEV)')
        ax.grid(True)
        
        # 动画更新函数
        def update_frame(frame_idx):
            ax.clear()
            ax.set_xlim(-50, 50)
            ax.set_ylim(-50, 50)
            ax.grid(True)
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_title(f'Frame {frame_idx+1}/{len(self.tracks_history)}')
            
            if frame_idx < len(self.tracks_history):
                visualize_tracking_results(self.tracks_history[frame_idx], ax)
            
            return ax,
            
        # 创建动画
        ani = FuncAnimation(fig, update_frame, frames=len(self.tracks_history), 
                            interval=1000/fps, blit=False)
        
        # 保存动画
        ani.save(filename, writer='ffmpeg', fps=fps, dpi=100)
        plt.close(fig)
        print(f"Animation saved to {filename}")
        
    def reset(self):
        """
        重置追踪系统
        """
        self.tracker.reset()
        self.frame_count = 0
        self.tracks_history = []
