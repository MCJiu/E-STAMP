# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

from opencood.tracking.kalman_tracker import KalmanTracker
from opencood.tracking.sort_tracker import SortTracker

def create_tracker(tracker_cfg):
    """
    根据配置创建追踪器
    
    Args:
        tracker_cfg: 追踪器配置字典，包含类型和参数
        
    Returns:
        tracker: 追踪器实例
    """
    tracker_type = tracker_cfg.get('type', 'kalman')
    tracker_args = tracker_cfg.get('args', {})
    
    if tracker_type.lower() == 'kalman':
        return KalmanTracker(tracker_args)
    elif tracker_type.lower() == 'sort':
        return SortTracker(tracker_args)
    else:
        raise ValueError(f"Unknown tracker type: {tracker_type}")
