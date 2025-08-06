# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import numpy as np
from scipy.optimize import linear_sum_assignment

from opencood.tracking.base_tracker import BaseTracker


class KalmanTracker(BaseTracker):
    """
    基于卡尔曼滤波的简单目标追踪器，适用于匀速运动模型
    """
    def __init__(self, args):
        """
        初始化卡尔曼追踪器
        
        Args:
            args: 包含追踪器参数的字典
        """
        super(KalmanTracker, self).__init__(args)
        self.dist_threshold = args.get('dist_threshold', 2.0)  # 关联的距离阈值
        
    def update(self, detections):
        """
        使用当前帧的检测结果更新轨迹
        
        Args:
            detections: 当前帧的检测结果，格式为numpy数组
            
        Returns:
            tracks: 更新后的轨迹，格式为numpy数组
        """
        # 获取当前的预测位置
        predictions = self.predict()
        
        # 如果没有活跃轨迹，则所有检测创建新轨迹
        if len(self.tracks) == 0:
            for i, det in enumerate(detections):
                self.tracks.append({
                    'id': self.next_id,
                    'bbox': det,
                    'age': 1,
                    'hits': 1,
                    'velocity': np.zeros(3),  # [vx, vy, vz]
                    'last_pos': det[:3],      # [x, y, z]
                    'time_since_update': 0
                })
                self.next_id += 1
        else:
            # 计算距离矩阵
            distance_matrix = np.zeros((len(detections), len(self.tracks)))
            for i, det in enumerate(detections):
                for j, track in enumerate(self.tracks):
                    distance_matrix[i, j] = np.linalg.norm(det[:3] - track['bbox'][:3])
            
            # 使用匈牙利算法进行匹配
            row_ind, col_ind = linear_sum_assignment(distance_matrix)
            
            # 筛选出距离小于阈值的匹配
            matches = []
            unmatched_dets = list(range(len(detections)))
            unmatched_tracks = list(range(len(self.tracks)))
            
            for i, j in zip(row_ind, col_ind):
                if distance_matrix[i, j] < self.dist_threshold:
                    matches.append((i, j))
                    unmatched_dets.remove(i)
                    unmatched_tracks.remove(j)
            
            # 更新匹配的轨迹
            for det_idx, trk_idx in matches:
                track = self.tracks[trk_idx]
                det = detections[det_idx]
                
                # 更新速度
                new_velocity = (det[:3] - track['last_pos']) / 1.0  # 假设帧间隔为1
                track['velocity'] = 0.7 * track['velocity'] + 0.3 * new_velocity  # 指数平滑
                
                # 更新位置和其他属性
                track['bbox'] = det
                track['last_pos'] = det[:3]
                track['hits'] += 1
                track['age'] += 1
                track['time_since_update'] = 0
            
            # 删除超过max_age的未匹配轨迹
            self.tracks = [t for i, t in enumerate(self.tracks) 
                          if (i not in unmatched_tracks) or (t['time_since_update'] < self.max_age)]
            
            # 为未匹配检测创建新轨迹
            for i in unmatched_dets:
                self.tracks.append({
                    'id': self.next_id,
                    'bbox': detections[i],
                    'age': 1,
                    'hits': 1,
                    'velocity': np.zeros(3),
                    'last_pos': detections[i][:3],
                    'time_since_update': 0
                })
                self.next_id += 1
        
        # 构建结果
        results = []
        for track in self.tracks:
            if track['hits'] >= self.min_hits:
                # 格式: [id, x, y, z, l, w, h, theta, score]
                result = np.concatenate(([track['id']], track['bbox']))
                results.append(result)
        
        return np.array(results) if results else np.empty((0, 9))
    
    def predict(self):
        """
        预测当前轨迹在下一帧的位置
        
        Returns:
            predictions: 预测的轨迹位置
        """
        predictions = []
        
        # 更新所有轨迹的状态
        for track in self.tracks:
            # 更新年龄和未更新时间
            track['age'] += 1
            track['time_since_update'] += 1
            
            # 使用速度进行简单预测
            predicted_pos = track['last_pos'] + track['velocity']
            
            # 更新边界框位置
            predicted_bbox = track['bbox'].copy()
            predicted_bbox[:3] = predicted_pos
            
            # 保存预测结果
            track['bbox'] = predicted_bbox
            predictions.append(predicted_bbox)
        
        return np.array(predictions) if predictions else np.empty((0, 8))
