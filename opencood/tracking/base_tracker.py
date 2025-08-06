# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import numpy as np
from abc import ABC, abstractmethod

class BaseTracker(ABC):
    """
    基础目标追踪器抽象类，所有追踪器都应该继承此类
    """
    def __init__(self, args):
        """
        初始化追踪器
        
        Args:
            args: 包含追踪器参数的字典
        """
        self.args = args
        self.tracks = []  # 当前活跃的轨迹列表
        self.max_age = args.get('max_age', 3)  # 无匹配时保留轨迹的最大帧数
        self.min_hits = args.get('min_hits', 3)  # 确认轨迹所需的最小匹配数
        self.next_id = 1  # 下一个可用的轨迹ID
        
    @abstractmethod
    def update(self, detections):
        """
        使用当前帧的检测结果更新轨迹
        
        Args:
            detections: 当前帧的检测结果，格式为numpy数组，
                        每行代表一个检测框 [x, y, z, l, w, h, theta, score, ...]
                        
        Returns:
            tracks: 更新后的轨迹，格式为numpy数组，
                   每行代表一个轨迹 [id, x, y, z, l, w, h, theta, score, ...]
        """
        return np.empty((0, 9))
    
    @abstractmethod
    def predict(self):
        """
        预测当前轨迹在下一帧的位置
        
        Returns:
            predictions: 预测的轨迹位置，格式为numpy数组
        """
        return np.empty((0, 8))
        
    def reset(self):
        """
        重置追踪器状态
        """
        self.tracks = []
        self.next_id = 1
