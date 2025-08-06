# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter

from opencood.tracking.base_tracker import BaseTracker


class KalmanBoxTracker(object):
    """
    使用Kalman滤波器跟踪单个目标的类
    状态空间为 [x, y, z, l, w, h, theta, vx, vy, vz]
    其中(x,y,z)是3D边界框中心点坐标，(l,w,h)是尺寸，theta是航向角，(vx,vy,vz)是速度
    """
    count = 0
    
    def __init__(self, bbox):
        """
        初始化跟踪器，将检测框作为初始状态
        
        Args:
            bbox: 检测框，格式为 [x, y, z, l, w, h, theta, score, ...]
        """
        # 定义8维状态空间 [x, y, z, l, w, h, theta, vx, vy, vz]
        # 观测为7维 [x, y, z, l, w, h, theta]
        dim_x = 10  # 状态向量维度
        dim_z = 7   # 观测向量维度
        
        self.kf = KalmanFilter(dim_x=dim_x, dim_z=dim_z)
        
        # 状态转移矩阵
        self.kf.F = np.eye(dim_x)
        self.kf.F[0, 7] = 1.0  # x 与 vx 关联
        self.kf.F[1, 8] = 1.0  # y 与 vy 关联
        self.kf.F[2, 9] = 1.0  # z 与 vz 关联
        
        # 测量函数 (将状态映射到观测)
        self.kf.H = np.zeros((dim_z, dim_x))
        self.kf.H[:7, :7] = np.eye(7)  # 观测前7个状态变量
        
        # 测量噪声
        self.kf.R *= 10.0
        
        # 过程噪声
        self.kf.Q[7:, 7:] *= 0.01  # 速度分量的过程噪声
        self.kf.Q[:7, :7] *= 0.1   # 位置和尺寸的过程噪声
        
        # 初始状态
        self.kf.x[:7] = bbox[:7].reshape((7, 1))
        self.kf.x[7:] = 0.0  # 初始速度为0
        
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hits = 1
        self.hit_streak = 1
        self.age = 0
        self.score = bbox[7] if len(bbox) > 7 else 1.0
        
    def update(self, bbox):
        """
        使用观测更新状态
        
        Args:
            bbox: 新的检测框 [x, y, z, l, w, h, theta, score, ...]
        """
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.score = bbox[7] if len(bbox) > 7 else 1.0
        self.kf.update(bbox[:7].reshape((7, 1)))
        
    def predict(self):
        """
        预测新状态
        
        Returns:
            预测的边界框 [x, y, z, l, w, h, theta, score]
        """
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        self.hit_streak = 0 if self.time_since_update > 0 else self.hit_streak
        return self.get_state()
        
    def get_state(self):
        """
        返回当前状态
        
        Returns:
            当前边界框状态 [x, y, z, l, w, h, theta, score]
        """
        state = self.kf.x[:7].flatten()
        return np.concatenate([state, [self.score]])


class SortTracker(BaseTracker):
    """
    基于SORT (Simple Online and Realtime Tracking)算法的3D目标追踪器
    """
    def __init__(self, args):
        """
        初始化SORT追踪器
        
        Args:
            args: 包含追踪器参数的字典，包括：
                max_age: 无匹配时保留轨迹的最大帧数
                min_hits: 确认轨迹所需的最小匹配数
                iou_threshold: 用于关联的IOU阈值
        """
        super(SortTracker, self).__init__(args)
        self.iou_threshold = args.get('iou_threshold', 0.3)
        
    def update(self, detections):
        """
        使用当前帧的检测结果更新轨迹
        
        Args:
            detections: 当前帧的检测结果，numpy数组，每行格式为 [x, y, z, l, w, h, theta, score, ...]
                        
        Returns:
            tracks: 更新后的轨迹，numpy数组，每行格式为 [id, x, y, z, l, w, h, theta, score, ...]
        """
        # 获取预测
        self.predict()
        
        # 如果没有检测结果
        if len(detections) == 0:
            # 返回已有轨迹
            ret = np.empty((0, 9))
            for track in self.tracks:
                if track.time_since_update < self.max_age:
                    state = track.get_state()
                    ret = np.vstack((ret, np.concatenate(([track.id], state))))
            return ret
            
        # 如果没有轨迹
        if len(self.tracks) == 0:
            # 为每个检测创建新轨迹
            for det in detections:
                trk = KalmanBoxTracker(det)
                self.tracks.append(trk)
            # 返回包含ID的轨迹
            ret = np.zeros((len(detections), 9))
            for i, trk in enumerate(self.tracks):
                state = trk.get_state()
                ret[i] = np.concatenate(([trk.id], state))
            return ret
            
        # 计算匹配
        matched, unmatched_dets, unmatched_trks = self._associate_detections_to_tracks(detections)
        
        # 更新匹配的轨迹
        for m in matched:
            self.tracks[m[1]].update(detections[m[0]])
            
        # 为未匹配的检测创建新轨迹
        for i in unmatched_dets:
            trk = KalmanBoxTracker(detections[i])
            self.tracks.append(trk)
            
        # 保留符合条件的轨迹
        self.tracks = [t for t in self.tracks if t.time_since_update < self.max_age]
        
        # 返回结果
        ret = np.empty((0, 9))
        for track in self.tracks:
            if track.time_since_update < 1 and (track.hit_streak >= self.min_hits or track.age <= self.min_hits):
                state = track.get_state()
                ret = np.vstack((ret, np.concatenate(([track.id], state))))
        return ret
        
    def predict(self):
        """
        预测所有轨迹的新状态
        
        Returns:
            预测的轨迹
        """
        predictions = []
        for track in self.tracks:
            pred = track.predict()
            predictions.append(pred)
        return np.array(predictions) if predictions else np.empty((0, 8))
        
    def _associate_detections_to_tracks(self, detections):
        """
        关联检测结果和轨迹
        
        Args:
            detections: 当前帧的检测结果
            
        Returns:
            matched: 匹配的检测和轨迹索引对
            unmatched_dets: 未匹配的检测索引
            unmatched_trks: 未匹配的轨迹索引
        """
        if len(self.tracks) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty(0, dtype=int)
            
        # 计算IoU矩阵
        iou_matrix = np.zeros((len(detections), len(self.tracks)))
        for d, det in enumerate(detections):
            for t, trk in enumerate(self.tracks):
                iou_matrix[d, t] = self._box3d_iou(det, trk.get_state())
                
        # 使用匈牙利算法进行匹配
        if min(iou_matrix.shape) > 0:
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_indices = np.stack((row_ind, col_ind), axis=1)
        else:
            matched_indices = np.empty((0, 2), dtype=int)
            
        # 过滤IoU低于阈值的匹配
        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] >= self.iou_threshold:
                matches.append(m)
        matched_indices = np.array(matches) if matches else np.empty((0, 2), dtype=int)
        
        # 未匹配的检测和轨迹
        unmatched_dets = np.setdiff1d(np.arange(len(detections)), matched_indices[:, 0])
        unmatched_trks = np.setdiff1d(np.arange(len(self.tracks)), matched_indices[:, 1])
        
        return matched_indices, unmatched_dets, unmatched_trks
        
    def _box3d_iou(self, box1, box2):
        """
        计算两个3D边界框的IoU
        
        Args:
            box1, box2: 3D边界框 [x, y, z, l, w, h, theta, ...]
            
        Returns:
            iou: 两个边界框的IoU值
        """
        # 简化为2D IoU计算 (BEV视图)
        # 提取中心点和尺寸
        x1, y1, _, l1, w1, _, theta1 = box1[:7]
        x2, y2, _, l2, w2, _, theta2 = box2[:7]
        
        # 简化计算：假设框是轴对齐的，仅使用中心点距离和尺寸计算重叠
        # 实际应用中应该考虑旋转
        dx = abs(x1 - x2)
        dy = abs(y1 - y2)
        
        # 计算重叠区域
        w_overlap = max(0, (l1 + l2) / 2 - dx)
        h_overlap = max(0, (w1 + w2) / 2 - dy)
        
        if w_overlap <= 0 or h_overlap <= 0:
            return 0
            
        # 计算重叠面积和并集面积
        overlap_area = w_overlap * h_overlap
        box1_area = l1 * w1
        box2_area = l2 * w2
        union_area = box1_area + box2_area - overlap_area
        
        return overlap_area / union_area
