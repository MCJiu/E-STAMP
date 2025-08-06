# -*- coding: utf-8 -*-
# Author: MCJiu  
# License: MIT License

import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict, deque
from typing import Dict, List, Any, Tuple, Optional
import logging

class SmartCollaborationModule:
    """
    智能协作选择模块，根据智能体质量动态选择协作伙伴
    """
    def __init__(self, confidence_threshold=0.7, performance_history_size=10, 
                 min_partners=1, max_partners=None):
        """
        初始化智能协作选择模块
        
        Args:
            confidence_threshold: 协作伙伴的最低质量阈值
            performance_history_size: 保存的历史性能记录数量
            min_partners: 最少协作伙伴数量
            max_partners: 最多协作伙伴数量
        """
        self.confidence_threshold = confidence_threshold
        self.performance_history = defaultdict(lambda: deque(maxlen=performance_history_size))
        self.history_size = performance_history_size
        self.min_partners = min_partners
        self.max_partners = max_partners
        
        # 性能评估指标权重
        self.weights = {
            'detection_accuracy': 0.4,
            'feature_quality': 0.3,
            'communication_reliability': 0.2,
            'computational_efficiency': 0.1
        }
        
        # 智能体黑名单（表现持续较差的智能体）
        self.blacklist = set()
        self.blacklist_threshold = 0.3
        self.blacklist_duration = 50  # 黑名单持续帧数
        self.blacklist_counter = defaultdict(int)
        
    def _evaluate_agent_quality(self, agent_id: str, agent_data: Dict[str, Any]) -> float:
        """
        评估单个智能体的质量 (基于V2V4Real数据集实际可用数据)
        
        Args:
            agent_id: 智能体ID
            agent_data: 智能体数据，包含检测结果、特征、传感器数据等
            
        Returns:
            质量评分 (0-1)
        """
        quality_score = 0.0
        weight_sum = 0.0
        
        # 1. 检测质量评估 (权重: 0.4) - 基于检测结果的置信度和数量
        detection_quality = self._evaluate_detection_quality(agent_data)
        quality_score += detection_quality * 0.4
        weight_sum += 0.4
        
        # 2. 传感器数据质量评估 (权重: 0.3) - 基于LiDAR点云密度和质量
        sensor_quality = self._evaluate_sensor_data_quality(agent_data)
        quality_score += sensor_quality * 0.3
        weight_sum += 0.3
        
        # 3. 空间位置可靠性评估 (权重: 0.2) - 基于GPS和姿态估计稳定性
        spatial_quality = self._evaluate_spatial_reliability(agent_data)
        quality_score += spatial_quality * 0.2
        weight_sum += 0.2
        
        # 4. 历史性能评估 (权重: 0.1) - 基于过往协作效果
        historical_quality = self._get_historical_performance(agent_id)
        quality_score += historical_quality * 0.1
        weight_sum += 0.1
        
        return quality_score / weight_sum if weight_sum > 0 else 0.0
    
    def _evaluate_detection_quality(self, agent_data: Dict[str, Any]) -> float:
        """
        评估检测质量 (基于检测结果的置信度和数量)
        
        Args:
            agent_data: 智能体数据
            
        Returns:
            检测质量评分 (0-1)
        """
        try:
            # 从检测结果中获取置信度信息
            if 'pred_score' in agent_data:
                scores = agent_data['pred_score']
                if isinstance(scores, torch.Tensor):
                    scores = scores.detach().cpu().numpy()
                if len(scores) > 0:
                    # 计算置信度统计
                    mean_confidence = np.mean(scores)
                    high_confidence_ratio = np.sum(scores > 0.7) / len(scores)
                    # 综合评分
                    quality = 0.6 * mean_confidence + 0.4 * high_confidence_ratio
                    return float(min(1.0, quality))
            
            # 如果没有置信度信息，基于检测数量评估
            if 'pred_box_tensor' in agent_data:
                boxes = agent_data['pred_box_tensor'] 
                if isinstance(boxes, torch.Tensor):
                    num_detections = boxes.shape[0] if len(boxes.shape) > 1 else len(boxes)
                else:
                    num_detections = len(boxes) if boxes is not None else 0
                # 假设合理的检测数量在5-20之间
                normalized_count = min(1.0, max(0.1, num_detections / 15.0))
                return normalized_count
                
            return 0.5  # 默认中等质量
        except Exception as e:
            logging.warning(f"检测质量评估失败: {e}")
            return 0.3
    
    def _evaluate_sensor_data_quality(self, agent_data: Dict[str, Any]) -> float:
        """
        评估传感器数据质量 (基于LiDAR点云密度和质量)
        
        Args:
            agent_data: 智能体数据
            
        Returns:
            传感器质量评分 (0-1)
        """
        try:
            # 评估LiDAR点云质量
            if 'lidar_np' in agent_data:
                lidar_data = agent_data['lidar_np']
                if lidar_data is not None and len(lidar_data) > 0:
                    # 点云密度评估
                    num_points = len(lidar_data)
                    # 假设正常点云数量在10000-50000之间
                    density_score = min(1.0, max(0.2, num_points / 30000.0))
                    
                    # 点云分布评估 (基于距离分布)
                    if len(lidar_data.shape) > 1 and lidar_data.shape[1] >= 3:
                        distances = np.linalg.norm(lidar_data[:, :3], axis=1)
                        # 评估距离分布的合理性
                        mean_distance = np.mean(distances)
                        distance_std = np.std(distances)
                        # 合理的距离范围和分布
                        distance_score = min(1.0, max(0.1, 
                            (1.0 - abs(mean_distance - 25.0) / 25.0) * 
                            (1.0 - min(distance_std, 15.0) / 15.0)))
                    else:
                        distance_score = 0.5
                    
                    return 0.7 * density_score + 0.3 * distance_score
            
            # 评估摄像头数据质量
            if 'camera_data' in agent_data:
                camera_data = agent_data['camera_data']
                if camera_data is not None and len(camera_data) > 0:
                    # 简单的图像质量评估 (假设可用即为中等质量)
                    return 0.6
            
            return 0.4  # 无传感器数据时的默认值
        except Exception as e:
            logging.warning(f"传感器质量评估失败: {e}")
            return 0.3
    
    def _evaluate_spatial_reliability(self, agent_data: Dict[str, Any]) -> float:
        """
        评估空间位置可靠性 (基于GPS和姿态估计稳定性)
        
        Args:
            agent_data: 智能体数据
            
        Returns:
            空间可靠性评分 (0-1)
        """
        try:
            quality_score = 0.0
            component_count = 0
            
            # 评估GPS质量
            if 'params' in agent_data and 'gps' in agent_data['params']:
                gps_data = agent_data['params']['gps']
                if gps_data is not None and len(gps_data) >= 6:
                    # GPS数据完整性检查
                    gps_score = 0.8  # 假设GPS数据可用即为较高质量
                    quality_score += gps_score
                    component_count += 1
            
            # 评估姿态估计质量
            if 'params' in agent_data and 'lidar_pose' in agent_data['params']:
                pose_data = agent_data['params']['lidar_pose']
                if pose_data is not None:
                    # 姿态数据可用性评估
                    pose_score = 0.7
                    quality_score += pose_score
                    component_count += 1
            
            # 评估运动状态
            if 'params' in agent_data and 'ego_speed' in agent_data['params']:
                speed = agent_data['params']['ego_speed']
                # 合理的速度范围评估
                if speed is not None:
                    speed_score = 0.9 if 0 <= speed <= 30 else 0.6  # m/s
                    quality_score += speed_score
                    component_count += 1
            
            return quality_score / component_count if component_count > 0 else 0.5
        except Exception as e:
            logging.warning(f"空间可靠性评估失败: {e}")
            return 0.4
    
    def _get_historical_performance(self, agent_id: str) -> float:
        """
        获取智能体的历史性能评分
        
        Args:
            agent_id: 智能体ID
            
        Returns:
            历史性能评分 (0-1)
        """
        if agent_id in self.performance_history:
            history = list(self.performance_history[agent_id])
            if history:
                # 使用指数移动平均
                weights = np.exp(np.linspace(-1, 0, len(history)))
                weights = weights / np.sum(weights)
                return float(np.average(history, weights=weights))
        return 0.5  # 新智能体默认中等性能
    
    def evaluate_agent_quality(self, agent_id: str, detections: Any, features: Any) -> Tuple[float, Dict[str, float]]:
        """
        公共接口：评估智能体质量
        
        Args:
            agent_id: 智能体ID
            detections: 检测结果
            features: 特征数据
            
        Returns:
            Tuple[质量评分, 详细评分字典]
        """
        # 整合数据
        agent_data = {
            'pred_score': getattr(detections, 'pred_score', None) if hasattr(detections, 'pred_score') else None,
            'pred_box_tensor': getattr(detections, 'pred_box_tensor', None) if hasattr(detections, 'pred_box_tensor') else None,
            'lidar_np': getattr(features, 'lidar_np', None) if hasattr(features, 'lidar_np') else None,
            'camera_data': getattr(features, 'camera_data', None) if hasattr(features, 'camera_data') else None,
            'params': getattr(features, 'params', None) if hasattr(features, 'params') else None
        }
        
        # 如果传入的是字典，直接使用
        if isinstance(detections, dict):
            agent_data.update(detections)
        if isinstance(features, dict):
            agent_data.update(features)
        
        # 计算总体质量评分
        overall_quality = self._evaluate_agent_quality(agent_id, agent_data)
        
        # 计算详细评分
        detailed_scores = {
            'detection_quality': self._evaluate_detection_quality(agent_data),
            'sensor_quality': self._evaluate_sensor_data_quality(agent_data), 
            'spatial_reliability': self._evaluate_spatial_reliability(agent_data),
            'historical_performance': self._get_historical_performance(agent_id)
        }
        
        return overall_quality, detailed_scores
    
    def select_collaboration_partners(self, ego_agent_id, available_agents, 
                                    current_detections, current_features):
        """
        为自车选择最优的协作伙伴
        
        Args:
            ego_agent_id: 自车智能体ID
            available_agents: 可用智能体列表
            current_detections: 当前帧各智能体的检测结果
            current_features: 当前帧各智能体的BEV特征
            
        Returns:
            selected_partners: 选中的协作伙伴ID列表
            partner_scores: 各伙伴的质量评分
        """
        # 过滤掉自身和黑名单中的智能体
        candidate_agents = [
            agent_id for agent_id in available_agents 
            if agent_id != ego_agent_id and agent_id not in self.blacklist
        ]
        
        if not candidate_agents:
            return [], {}
        
        # 评估各候选智能体的质量
        agent_scores = {}
        for agent_id in candidate_agents:
            if agent_id in current_detections and agent_id in current_features:
                quality_score, _ = self.evaluate_agent_quality(
                    agent_id, 
                    current_detections[agent_id], 
                    current_features[agent_id]
                )
                
                # 结合历史性能
                historical_score = self._get_historical_score(agent_id)
                combined_score = 0.7 * quality_score + 0.3 * historical_score
                agent_scores[agent_id] = combined_score
        
        # 选择高质量的协作伙伴
        selected_partners = []
        partner_scores = {}
        
        # 按质量评分排序
        sorted_agents = sorted(agent_scores.items(), key=lambda x: x[1], reverse=True)
        
        for agent_id, score in sorted_agents:
            if score >= self.confidence_threshold:
                selected_partners.append(agent_id)
                partner_scores[agent_id] = score
                
                # 检查是否达到最大协作伙伴数量
                if self.max_partners and len(selected_partners) >= self.max_partners:
                    break
        
        # 确保至少有最少数量的协作伙伴
        if len(selected_partners) < self.min_partners and len(sorted_agents) > 0:
            remaining_needed = self.min_partners - len(selected_partners)
            for agent_id, score in sorted_agents[len(selected_partners):]:
                if agent_id not in selected_partners:
                    selected_partners.append(agent_id)
                    partner_scores[agent_id] = score
                    remaining_needed -= 1
                    if remaining_needed <= 0:
                        break
        
        logging.info(f"Agent {ego_agent_id} selected partners: {selected_partners}")
        logging.info(f"Partner scores: {partner_scores}")
        
        return selected_partners, partner_scores
    
    def _evaluate_detection_accuracy(self, detection_results, ground_truth):
        """评估检测准确率"""
        if not detection_results or not ground_truth:
            return 0.0
            
        # 简化的IoU计算和匹配
        # 实际实现中应该使用更精确的评估方法
        try:
            if isinstance(detection_results, dict) and 'pred_box_tensor' in detection_results:
                pred_boxes = detection_results['pred_box_tensor']
                gt_boxes = ground_truth.get('object_bbx_center', torch.empty(0, 7))
                
                if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
                    return 0.0 if gt_boxes.numel() > 0 else 1.0
                
                # 计算简化的检测精度
                num_predictions = pred_boxes.shape[0]
                num_ground_truth = gt_boxes.shape[0]
                
                # 基于数量差异的简化评估
                quantity_accuracy = 1.0 - abs(num_predictions - num_ground_truth) / max(num_predictions, num_ground_truth, 1)
                
                return max(0.0, min(1.0, quantity_accuracy))
        except Exception as e:
            logging.warning(f"Detection accuracy evaluation failed: {e}")
            return 0.5
            
        return 0.5
    
    def _evaluate_detection_confidence(self, detection_results):
        """基于检测置信度评估质量"""
        try:
            if isinstance(detection_results, dict) and 'pred_box_tensor' in detection_results:
                pred_boxes = detection_results['pred_box_tensor']
                if pred_boxes.numel() == 0:
                    return 0.0
                
                # 假设最后一列是置信度分数
                if pred_boxes.shape[1] > 7:
                    confidence_scores = pred_boxes[:, 7]
                    return float(torch.mean(confidence_scores).clamp(0, 1))
        except Exception:
            pass
        
        return 0.5
    
    def _evaluate_feature_quality(self, bev_features):
        """评估BEV特征质量"""
        if bev_features is None or bev_features.numel() == 0:
            return 0.0
        
        try:
            # 特征多样性：计算特征的标准差
            feature_std = torch.std(bev_features).item()
            diversity_score = min(1.0, feature_std / 0.5)  # 归一化
            
            # 特征稀疏性：非零元素比例
            non_zero_ratio = (bev_features != 0).float().mean().item()
            sparsity_score = non_zero_ratio
            
            # 特征幅度：平均绝对值
            magnitude_score = torch.mean(torch.abs(bev_features)).item()
            magnitude_score = min(1.0, magnitude_score)
            
            # 综合特征质量评分
            feature_quality = 0.4 * diversity_score + 0.3 * sparsity_score + 0.3 * magnitude_score
            
            return max(0.0, min(1.0, feature_quality))
            
        except Exception as e:
            logging.warning(f"Feature quality evaluation failed: {e}")
            return 0.5
    
    def _evaluate_communication_reliability(self, communication_delay):
        """评估通信可靠性"""
        # 基于通信延迟的可靠性评估
        if communication_delay <= 0.01:  # 10ms以内
            return 1.0
        elif communication_delay <= 0.05:  # 50ms以内
            return 0.8
        elif communication_delay <= 0.1:   # 100ms以内
            return 0.6
        elif communication_delay <= 0.2:   # 200ms以内
            return 0.4
        else:
            return 0.2
    
    def _evaluate_computational_efficiency(self, processing_time):
        """评估计算效率"""
        # 基于处理时间的效率评估
        if processing_time <= 0.02:  # 20ms以内
            return 1.0
        elif processing_time <= 0.05:  # 50ms以内
            return 0.8
        elif processing_time <= 0.1:   # 100ms以内
            return 0.6
        elif processing_time <= 0.2:   # 200ms以内
            return 0.4
        else:
            return 0.2
    
    def _get_historical_score(self, agent_id):
        """获取智能体的历史平均评分"""
        if agent_id not in self.performance_history:
            return 0.5  # 默认中等评分
        
        history = self.performance_history[agent_id]
        if not history:
            return 0.5
        
        recent_scores = [record['quality_score'] for record in history]
        return np.mean(recent_scores)
    
    def _update_blacklist_status(self, agent_id, quality_score):
        """更新智能体黑名单状态"""
        if quality_score < self.blacklist_threshold:
            self.blacklist_counter[agent_id] += 1
            if self.blacklist_counter[agent_id] >= self.blacklist_duration:
                self.blacklist.add(agent_id)
                logging.warning(f"Agent {agent_id} added to blacklist due to poor performance")
        else:
            # 重置计数器
            self.blacklist_counter[agent_id] = 0
            # 如果在黑名单中且性能改善，移出黑名单
            if agent_id in self.blacklist and quality_score > self.confidence_threshold:
                self.blacklist.remove(agent_id)
                logging.info(f"Agent {agent_id} removed from blacklist due to improved performance")
    
    def get_collaboration_statistics(self):
        """获取协作统计信息"""
        stats = {
            'total_agents_evaluated': len(self.performance_history),
            'blacklisted_agents': len(self.blacklist),
            'average_quality_scores': {},
            'collaboration_recommendations': {}
        }
        
        for agent_id, history in self.performance_history.items():
            if history:
                scores = [record['quality_score'] for record in history]
                stats['average_quality_scores'][agent_id] = np.mean(scores)
                stats['collaboration_recommendations'][agent_id] = (
                    'recommended' if np.mean(scores) >= self.confidence_threshold else 'not_recommended'
                )
        
        return stats
    
    def reset_agent_history(self, agent_id):
        """重置特定智能体的历史记录"""
        if agent_id in self.performance_history:
            self.performance_history[agent_id].clear()
        if agent_id in self.blacklist:
            self.blacklist.remove(agent_id)
        self.blacklist_counter[agent_id] = 0
    
    def update_collaboration_threshold(self, new_threshold):
        """动态更新协作阈值"""
        self.confidence_threshold = max(0.0, min(1.0, new_threshold))
        logging.info(f"Collaboration threshold updated to {self.confidence_threshold}")
