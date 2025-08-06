# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
from collections import defaultdict
import logging


class InformationCapacityEvaluator:
    """
    评估不同BEV特征的信息容量，选择最优协议BEV
    """
    def __init__(self, metrics=['entropy', 'mutual_info', 'feature_diversity', 'spatial_coverage'], 
                 weights=None, history_size=20):
        """
        初始化信息容量评估器
        
        Args:
            metrics: 评估指标列表
            weights: 各指标权重，如果为None则使用默认权重
            history_size: 历史记录长度
        """
        self.metrics = metrics
        self.weights = weights or {
            'entropy': 0.3,
            'mutual_info': 0.3,
            'feature_diversity': 0.2,
            'spatial_coverage': 0.2
        }
        self.capacity_history = defaultdict(list)
        self.history_size = history_size
        
        # 归一化参数
        self.normalization_params = {
            'entropy': {'min': 0.0, 'max': 10.0},
            'mutual_info': {'min': 0.0, 'max': 5.0},
            'feature_diversity': {'min': 0.0, 'max': 1.0},
            'spatial_coverage': {'min': 0.0, 'max': 1.0}
        }
    
    def calculate_entropy(self, bev_features):
        """
        计算BEV特征的信息熵
        
        Args:
            bev_features: BEV特征张量 [B, C, H, W]
            
        Returns:
            entropy_score: 信息熵分数
        """
        try:
            if bev_features.numel() == 0:
                return 0.0
            
            # 将BEV特征展平并移到CPU
            flattened = bev_features.detach().cpu().numpy().flatten()
            
            # 过滤极值和无效值
            flattened = flattened[np.isfinite(flattened)]
            if len(flattened) == 0:
                return 0.0
            
            # 使用直方图近似概率分布
            hist, _ = np.histogram(flattened, bins=min(50, len(np.unique(flattened))), density=True)
            hist = hist[hist > 0]  # 移除零概率
            
            if len(hist) == 0:
                return 0.0
            
            # 计算信息熵
            entropy_value = entropy(hist, base=2)  # 使用2为底的对数
            
            return float(entropy_value)
            
        except Exception as e:
            logging.warning(f"Entropy calculation failed: {e}")
            return 0.0
    
    def calculate_mutual_information(self, bev_features, gt_labels):
        """
        计算BEV特征与真值标签的互信息
        
        Args:
            bev_features: BEV特征张量
            gt_labels: 真值标签
            
        Returns:
            mutual_info_score: 互信息分数
        """
        try:
            if bev_features.numel() == 0 or gt_labels is None:
                return 0.0
            
            # 量化特征和标签
            features_discrete = self._discretize_features(bev_features, bins=20)
            labels_discrete = self._discretize_labels(gt_labels, bins=20)
            
            # 确保两个数组有相同的形状
            min_size = min(features_discrete.size, labels_discrete.size)
            if min_size == 0:
                return 0.0
            
            features_flat = features_discrete.flatten()[:min_size]
            labels_flat = labels_discrete.flatten()[:min_size]
            
            # 计算互信息
            mi_score = mutual_info_score(features_flat, labels_flat)
            
            return float(mi_score)
            
        except Exception as e:
            logging.warning(f"Mutual information calculation failed: {e}")
            return 0.0
    
    def calculate_feature_diversity(self, bev_features):
        """
        计算特征多样性
        
        Args:
            bev_features: BEV特征张量 [B, C, H, W]
            
        Returns:
            diversity_score: 特征多样性分数
        """
        try:
            if bev_features.numel() == 0 or bev_features.dim() != 4:
                return 0.0
            
            b, c, h, w = bev_features.shape
            if c <= 1:
                return 0.0
            
            # 重塑特征以便计算通道间相关性
            features_reshaped = bev_features.view(b, c, -1).mean(dim=0)  # [C, H*W]
            
            # 计算通道间相关矩阵
            correlation_matrix = torch.corrcoef(features_reshaped)
            
            # 处理NaN值
            correlation_matrix = torch.nan_to_num(correlation_matrix, nan=0.0)
            
            # 计算多样性：1 - 平均绝对相关性（排除对角线）
            mask = ~torch.eye(c, dtype=torch.bool, device=correlation_matrix.device)
            if mask.sum() == 0:
                return 0.0
            
            avg_correlation = correlation_matrix[mask].abs().mean()
            diversity = 1.0 - avg_correlation
            
            return float(torch.clamp(diversity, 0.0, 1.0))
            
        except Exception as e:
            logging.warning(f"Feature diversity calculation failed: {e}")
            return 0.0
    
    def calculate_spatial_coverage(self, bev_features, threshold=0.1):
        """
        计算空间覆盖度
        
        Args:
            bev_features: BEV特征张量 [B, C, H, W]
            threshold: 激活阈值
            
        Returns:
            coverage_score: 空间覆盖度分数
        """
        try:
            if bev_features.numel() == 0:
                return 0.0
            
            # 计算特征的空间激活图
            spatial_activation = torch.mean(torch.abs(bev_features), dim=1)  # [B, H, W]
            
            # 计算激活区域的比例
            active_regions = (spatial_activation > threshold).float()
            coverage_ratio = torch.mean(active_regions)
            
            return float(coverage_ratio)
            
        except Exception as e:
            logging.warning(f"Spatial coverage calculation failed: {e}")
            return 0.0
    
    def evaluate_capacity(self, agent_id, bev_features, gt_labels=None):
        """
        综合评估智能体的信息容量
        
        Args:
            agent_id: 智能体ID
            bev_features: BEV特征张量
            gt_labels: 真值标签（可选）
            
        Returns:
            capacity_score: 信息容量分数
            detailed_scores: 详细分数字典
        """
        detailed_scores = {}
        
        # 计算各项指标
        if 'entropy' in self.metrics:
            entropy_score = self.calculate_entropy(bev_features)
            detailed_scores['entropy'] = entropy_score
        
        if 'mutual_info' in self.metrics and gt_labels is not None:
            mi_score = self.calculate_mutual_information(bev_features, gt_labels)
            detailed_scores['mutual_info'] = mi_score
        
        if 'feature_diversity' in self.metrics:
            diversity_score = self.calculate_feature_diversity(bev_features)
            detailed_scores['feature_diversity'] = diversity_score
        
        if 'spatial_coverage' in self.metrics:
            coverage_score = self.calculate_spatial_coverage(bev_features)
            detailed_scores['spatial_coverage'] = coverage_score
        
        # 归一化分数
        normalized_scores = {}
        for metric, score in detailed_scores.items():
            if metric in self.normalization_params:
                min_val = self.normalization_params[metric]['min']
                max_val = self.normalization_params[metric]['max']
                normalized_score = (score - min_val) / (max_val - min_val)
                normalized_scores[metric] = max(0.0, min(1.0, normalized_score))
            else:
                normalized_scores[metric] = score
        
        # 计算加权综合分数
        capacity_score = sum(
            normalized_scores.get(metric, 0.0) * self.weights.get(metric, 0.0)
            for metric in self.metrics
        )
        
        # 更新历史记录
        self.capacity_history[agent_id].append({
            'capacity_score': capacity_score,
            'detailed_scores': detailed_scores,
            'normalized_scores': normalized_scores
        })
        
        # 保持历史记录长度
        if len(self.capacity_history[agent_id]) > self.history_size:
            self.capacity_history[agent_id].pop(0)
        
        return capacity_score, detailed_scores
    
    def select_protocol_agent(self, agent_features, gt_labels=None, exclude_agents=None):
        """
        选择信息容量最大的智能体作为协议
        
        Args:
            agent_features: 各智能体的BEV特征字典 {agent_id: features}
            gt_labels: 真值标签字典（可选）
            exclude_agents: 排除的智能体ID列表
            
        Returns:
            protocol_agent: 选中的协议智能体ID
            capacity_scores: 各智能体的容量分数字典
            detailed_results: 详细评估结果
        """
        capacity_scores = {}
        detailed_results = {}
        exclude_agents = exclude_agents or []
        
        for agent_id, features in agent_features.items():
            if agent_id in exclude_agents:
                continue
                
            labels = gt_labels.get(agent_id) if gt_labels else None
            capacity_score, detailed_scores = self.evaluate_capacity(agent_id, features, labels)
            
            capacity_scores[agent_id] = capacity_score
            detailed_results[agent_id] = detailed_scores
        
        if not capacity_scores:
            return None, {}, {}
        
        # 结合历史性能选择协议智能体
        final_scores = {}
        for agent_id, current_score in capacity_scores.items():
            historical_score = self._get_historical_average(agent_id)
            # 当前分数权重70%，历史分数权重30%
            final_score = 0.7 * current_score + 0.3 * historical_score
            final_scores[agent_id] = final_score
        
        # 选择容量最大的智能体
        if final_scores:
            protocol_agent = max(final_scores.keys(), key=lambda x: final_scores[x])
        else:
            protocol_agent = None
        
        logging.info(f"Selected protocol agent: {protocol_agent}")
        logging.info(f"Capacity scores: {capacity_scores}")
        logging.info(f"Final scores (with history): {final_scores}")
        
        return protocol_agent, capacity_scores, detailed_results
    
    def _get_historical_average(self, agent_id):
        """获取智能体的历史平均容量分数"""
        if agent_id not in self.capacity_history or not self.capacity_history[agent_id]:
            return 0.5  # 默认中等分数
        
        recent_scores = [record['capacity_score'] for record in self.capacity_history[agent_id]]
        return np.mean(recent_scores)
    
    def _discretize_features(self, features, bins=20):
        """将连续特征离散化"""
        try:
            features_np = features.detach().cpu().numpy()
            min_val = np.min(features_np)
            max_val = np.max(features_np)
            
            if min_val == max_val:
                return np.zeros_like(features_np, dtype=int)
            
            discretized = np.floor((features_np - min_val) / (max_val - min_val) * (bins - 1))
            return discretized.astype(int)
            
        except Exception as e:
            logging.warning(f"Feature discretization failed: {e}")
            return np.zeros(features.shape, dtype=int)
    
    def _discretize_labels(self, labels, bins=20):
        """将连续标签离散化"""
        try:
            if isinstance(labels, dict):
                # 如果标签是字典，尝试提取主要标签信息
                if 'object_bbx_center' in labels:
                    labels_tensor = labels['object_bbx_center']
                elif 'pos_equal_one' in labels:
                    labels_tensor = labels['pos_equal_one']
                else:
                    # 使用第一个可用的张量
                    labels_tensor = next(iter(labels.values()))
            else:
                labels_tensor = labels
            
            return self._discretize_features(labels_tensor, bins)
            
        except Exception as e:
            logging.warning(f"Label discretization failed: {e}")
            return np.array([0])
    
    def get_capacity_statistics(self):
        """获取信息容量统计信息"""
        stats = {
            'total_agents_evaluated': len(self.capacity_history),
            'average_capacity_scores': {},
            'best_performing_agents': {},
            'metric_statistics': {}
        }
        
        all_scores_by_metric = defaultdict(list)
        
        for agent_id, history in self.capacity_history.items():
            if history:
                capacity_scores = [record['capacity_score'] for record in history]
                stats['average_capacity_scores'][agent_id] = np.mean(capacity_scores)
                
                # 收集各指标的统计信息
                for record in history:
                    for metric, score in record['detailed_scores'].items():
                        all_scores_by_metric[metric].append(score)
        
        # 计算各指标的统计信息
        for metric, scores in all_scores_by_metric.items():
            stats['metric_statistics'][metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores)
            }
        
        # 找出表现最好的智能体
        if stats['average_capacity_scores']:
            best_agent = max(stats['average_capacity_scores'], 
                           key=stats['average_capacity_scores'].get)
            stats['best_performing_agents']['overall'] = best_agent
        
        return stats
    
    def update_weights(self, new_weights):
        """更新各指标的权重"""
        total_weight = sum(new_weights.values())
        if total_weight > 0:
            # 归一化权重
            self.weights = {metric: weight / total_weight 
                          for metric, weight in new_weights.items()}
            logging.info(f"Updated capacity evaluation weights: {self.weights}")
    
    def reset_agent_history(self, agent_id):
        """重置特定智能体的历史记录"""
        if agent_id in self.capacity_history:
            self.capacity_history[agent_id].clear()
            logging.info(f"Reset capacity history for agent {agent_id}")


class AdaptiveProtocolSelector:
    """
    自适应协议选择器，集成信息容量评估和智能协作选择
    """
    def __init__(self, capacity_evaluator=None, collaboration_module=None,
                 protocol_switch_threshold=0.1, min_frames_before_switch=10):
        """
        初始化自适应协议选择器
        
        Args:
            capacity_evaluator: 信息容量评估器
            collaboration_module: 智能协作选择模块
            protocol_switch_threshold: 协议切换阈值
            min_frames_before_switch: 协议切换前的最小帧数
        """
        self.capacity_evaluator = capacity_evaluator or InformationCapacityEvaluator()
        self.collaboration_module = collaboration_module
        self.protocol_switch_threshold = protocol_switch_threshold
        self.min_frames_before_switch = min_frames_before_switch
        
        self.current_protocol = None
        self.frames_since_last_switch = 0
        self.protocol_performance_history = defaultdict(list)
    
    def select_optimal_protocol(self, agent_features, agent_detections=None, 
                              gt_labels=None, force_update=False):
        """
        选择最优协议智能体
        
        Args:
            agent_features: 各智能体的BEV特征
            agent_detections: 各智能体的检测结果
            gt_labels: 真值标签
            force_update: 是否强制更新协议
            
        Returns:
            selected_protocol: 选中的协议智能体ID
            should_switch: 是否应该切换协议
            selection_info: 选择详细信息
        """
        # 使用信息容量评估选择候选协议
        protocol_candidate, capacity_scores, detailed_results = \
            self.capacity_evaluator.select_protocol_agent(agent_features, gt_labels)
        
        # 如果启用了智能协作选择，进一步筛选
        if self.collaboration_module and agent_detections:
            # 评估协议候选者的协作质量
            quality_score, _ = self.collaboration_module.evaluate_agent_quality(
                protocol_candidate, 
                agent_detections.get(protocol_candidate, {}),
                agent_features.get(protocol_candidate),
                gt_labels
            )
            
            # 如果质量不达标，选择次优候选者
            if quality_score < self.collaboration_module.confidence_threshold:
                # 按容量分数排序，选择质量达标的最高分者
                sorted_agents = sorted(capacity_scores.items(), 
                                     key=lambda x: x[1], reverse=True)
                
                for agent_id, _ in sorted_agents:
                    if agent_id in agent_detections and agent_id in agent_features:
                        quality_score, _ = self.collaboration_module.evaluate_agent_quality(
                            agent_id, 
                            agent_detections[agent_id],
                            agent_features[agent_id],
                            gt_labels
                        )
                        if quality_score >= self.collaboration_module.confidence_threshold:
                            protocol_candidate = agent_id
                            break
        
        # 决定是否切换协议
        should_switch = self._should_switch_protocol(
            protocol_candidate, capacity_scores, force_update
        )
        
        if should_switch:
            self.current_protocol = protocol_candidate
            self.frames_since_last_switch = 0
            logging.info(f"Protocol switched to: {protocol_candidate}")
        else:
            self.frames_since_last_switch += 1
        
        selection_info = {
            'capacity_scores': capacity_scores,
            'detailed_results': detailed_results,
            'current_protocol': self.current_protocol,
            'frames_since_switch': self.frames_since_last_switch,
            'switch_decision': should_switch
        }
        
        return self.current_protocol, should_switch, selection_info
    
    def _should_switch_protocol(self, new_protocol, capacity_scores, force_update):
        """判断是否应该切换协议"""
        if force_update or self.current_protocol is None:
            return True
        
        if self.frames_since_last_switch < self.min_frames_before_switch:
            return False
        
        current_score = capacity_scores.get(self.current_protocol, 0.0)
        new_score = capacity_scores.get(new_protocol, 0.0)
        
        # 如果新协议显著更优，则切换
        if new_score - current_score > self.protocol_switch_threshold:
            return True
        
        return False
