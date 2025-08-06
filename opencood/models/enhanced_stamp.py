# -*- coding: utf-8 -*-
# Author: MCJiu
# License: MIT License

import torch
import torch.nn as nn
from opencood.models.collaboration.smart_collaboration import SmartCollaborationModule
from opencood.models.protocol_selection.information_capacity import (
    InformationCapacityEvaluator, 
    AdaptiveProtocolSelector
)
import logging


class EnhancedSTAMP(nn.Module):
    """
    增强版STAMP框架，集成智能协作选择和信息容量导向的协议BEV选择
    """
    def __init__(self, base_model, args):
        """
        初始化增强版STAMP
        
        Args:
            base_model: 基础STAMP模型
            args: 配置参数
        """
        super(EnhancedSTAMP, self).__init__()
        
        self.base_model = base_model
        self.args = args
        
        # 智能协作选择模块
        self.smart_collaboration = SmartCollaborationModule(
            confidence_threshold=args.get('collaboration_threshold', 0.7),
            performance_history_size=args.get('performance_history_size', 10),
            min_partners=args.get('min_partners', 1),
            max_partners=args.get('max_partners', None)
        )
        
        # 信息容量评估器
        capacity_metrics = args.get('capacity_metrics', ['entropy', 'mutual_info', 'feature_diversity'])
        capacity_weights = args.get('capacity_weights', None)
        self.capacity_evaluator = InformationCapacityEvaluator(
            metrics=capacity_metrics,
            weights=capacity_weights,
            history_size=args.get('capacity_history_size', 20)
        )
        
        # 自适应协议选择器
        self.protocol_selector = AdaptiveProtocolSelector(
            capacity_evaluator=self.capacity_evaluator,
            collaboration_module=self.smart_collaboration,
            protocol_switch_threshold=args.get('protocol_switch_threshold', 0.1),
            min_frames_before_switch=args.get('min_frames_before_switch', 10)
        )
        
        # 功能开关
        self.enable_smart_collaboration = args.get('enable_smart_collaboration', True)
        self.enable_adaptive_protocol = args.get('enable_adaptive_protocol', True)
        
        # 统计信息
        self.frame_count = 0
        self.collaboration_history = []
        self.protocol_history = []
        
    def forward(self, data_dict):
        """
        前向传播，集成智能协作选择和协议选择
        
        Args:
            data_dict: 输入数据字典
            
        Returns:
            output_dict: 输出结果字典
        """
        self.frame_count += 1
        
        # 提取各智能体的特征和检测结果
        agent_features = self._extract_agent_features(data_dict)
        agent_detections = self._extract_agent_detections(data_dict) if hasattr(self, '_extract_agent_detections') else {}
        gt_labels = data_dict.get('label_dict', None)
        
        # 协议选择（如果启用）
        if self.enable_adaptive_protocol and len(agent_features) > 1:
            selected_protocol, protocol_switched, protocol_info = \
                self.protocol_selector.select_optimal_protocol(
                    agent_features, agent_detections, gt_labels
                )
            
            # 记录协议选择历史
            self.protocol_history.append({
                'frame': self.frame_count,
                'selected_protocol': selected_protocol,
                'switched': protocol_switched,
                'capacity_scores': protocol_info.get('capacity_scores', {})
            })
            
            # 更新数据字典以使用选定的协议
            data_dict = self._apply_protocol_selection(data_dict, selected_protocol)
        
        # 智能协作选择（如果启用）
        if self.enable_smart_collaboration and len(agent_features) > 1:
            enhanced_data_dict = self._apply_smart_collaboration(
                data_dict, agent_features, agent_detections, gt_labels
            )
        else:
            enhanced_data_dict = data_dict
        
        # 使用基础模型进行前向传播
        output_dict = self.base_model(enhanced_data_dict)
        
        # 添加增强信息到输出
        if self.training:
            output_dict['enhancement_info'] = {
                'frame_count': self.frame_count,
                'smart_collaboration_enabled': self.enable_smart_collaboration,
                'adaptive_protocol_enabled': self.enable_adaptive_protocol,
                'collaboration_stats': self.get_collaboration_statistics(),
                'protocol_stats': self.get_protocol_statistics()
            }
        
        return output_dict
    
    def _extract_agent_features(self, data_dict):
        """
        从数据字典中提取各智能体的BEV特征
        
        Args:
            data_dict: 输入数据字典
            
        Returns:
            agent_features: 各智能体特征字典 {agent_id: features}
        """
        agent_features = {}
        
        try:
            # 根据STAMP的数据结构提取特征
            if 'processed_lidar' in data_dict:
                processed_lidar = data_dict['processed_lidar']
                record_len = data_dict['record_len']
                
                # 根据record_len分割各智能体的数据
                start_idx = 0
                for i, length in enumerate(record_len):
                    end_idx = start_idx + length
                    agent_data = processed_lidar[start_idx:end_idx]
                    
                    # 如果有编码器，先编码获得BEV特征
                    if hasattr(self.base_model, 'backbone') and hasattr(self.base_model.backbone, 'encoder'):
                        with torch.no_grad():
                            bev_features = self.base_model.backbone.encoder(agent_data)
                    else:
                        # 否则直接使用处理后的数据作为特征
                        bev_features = agent_data
                    
                    agent_features[f'agent_{i}'] = bev_features
                    start_idx = end_idx
            
            # 如果已经有BEV特征
            elif 'spatial_features' in data_dict:
                spatial_features = data_dict['spatial_features']
                record_len = data_dict['record_len']
                
                start_idx = 0
                for i, length in enumerate(record_len):
                    end_idx = start_idx + length
                    agent_features[f'agent_{i}'] = spatial_features[start_idx:end_idx]
                    start_idx = end_idx
            
            # 处理其他可能的特征格式
            elif 'ego' in data_dict and isinstance(data_dict['ego'], dict):
                for agent_id, agent_data in data_dict.items():
                    if isinstance(agent_data, torch.Tensor):
                        agent_features[agent_id] = agent_data
            
        except Exception as e:
            logging.warning(f"Failed to extract agent features: {e}")
            # 使用默认特征
            agent_features['agent_0'] = torch.randn(1, 64, 128, 128)
        
        return agent_features
    
    def _apply_protocol_selection(self, data_dict, selected_protocol):
        """
        应用协议选择结果到数据字典
        
        Args:
            data_dict: 原始数据字典
            selected_protocol: 选定的协议智能体ID
            
        Returns:
            modified_data_dict: 修改后的数据字典
        """
        # 创建数据字典的副本
        modified_data_dict = data_dict.copy()
        
        # 在这里实现协议选择的具体逻辑
        # 例如：重新排列智能体顺序，将选定的协议智能体放在首位
        try:
            if 'record_len' in modified_data_dict:
                record_len = modified_data_dict['record_len']
                protocol_idx = int(selected_protocol.split('_')[-1]) if '_' in selected_protocol else 0
                
                if 0 <= protocol_idx < len(record_len):
                    # 重新排列record_len，将协议智能体放在首位
                    new_record_len = [record_len[protocol_idx]]
                    new_record_len.extend([record_len[i] for i in range(len(record_len)) if i != protocol_idx])
                    modified_data_dict['record_len'] = new_record_len
                    
                    # 相应地重新排列其他数据
                    if 'processed_lidar' in modified_data_dict:
                        processed_lidar = modified_data_dict['processed_lidar']
                        # 重新排列lidar数据
                        # 这里需要根据实际的数据结构进行调整
                        pass
        
        except Exception as e:
            logging.warning(f"Failed to apply protocol selection: {e}")
        
        return modified_data_dict
    
    def _apply_smart_collaboration(self, data_dict, agent_features, agent_detections, gt_labels):
        """
        应用智能协作选择
        
        Args:
            data_dict: 数据字典
            agent_features: 智能体特征
            agent_detections: 智能体检测结果
            gt_labels: 真值标签
            
        Returns:
            enhanced_data_dict: 增强后的数据字典
        """
        enhanced_data_dict = data_dict.copy()
        
        try:
            # 为每个智能体选择协作伙伴
            all_agents = list(agent_features.keys())
            collaboration_pairs = {}
            
            for ego_agent in all_agents:
                # 选择协作伙伴
                partners, partner_scores = self.smart_collaboration.select_collaboration_partners(
                    ego_agent, all_agents, agent_detections, agent_features
                )
                
                collaboration_pairs[ego_agent] = {
                    'partners': partners,
                    'scores': partner_scores
                }
            
            # 记录协作历史
            self.collaboration_history.append({
                'frame': self.frame_count,
                'collaboration_pairs': collaboration_pairs
            })
            
            # 应用协作选择结果（修改数据字典以反映协作决策）
            enhanced_data_dict['collaboration_info'] = collaboration_pairs
            
        except Exception as e:
            logging.warning(f"Failed to apply smart collaboration: {e}")
        
        return enhanced_data_dict
    
    def get_collaboration_statistics(self):
        """获取协作统计信息"""
        try:
            return self.smart_collaboration.get_collaboration_statistics()
        except Exception:
            return {}
    
    def get_protocol_statistics(self):
        """获取协议选择统计信息"""
        try:
            stats = self.capacity_evaluator.get_capacity_statistics()
            stats['protocol_history'] = self.protocol_history[-10:]  # 最近10次记录
            return stats
        except Exception:
            return {}
    
    def reset_enhancement_modules(self):
        """重置增强模块的状态"""
        self.frame_count = 0
        self.collaboration_history.clear()
        self.protocol_history.clear()
        
        # 重置子模块
        if hasattr(self.smart_collaboration, 'performance_history'):
            self.smart_collaboration.performance_history.clear()
        if hasattr(self.capacity_evaluator, 'capacity_history'):
            self.capacity_evaluator.capacity_history.clear()
    
    def update_enhancement_config(self, new_config):
        """更新增强模块配置"""
        if 'collaboration_threshold' in new_config:
            self.smart_collaboration.update_collaboration_threshold(
                new_config['collaboration_threshold']
            )
        
        if 'capacity_weights' in new_config:
            self.capacity_evaluator.update_weights(new_config['capacity_weights'])
        
        if 'enable_smart_collaboration' in new_config:
            self.enable_smart_collaboration = new_config['enable_smart_collaboration']
        
        if 'enable_adaptive_protocol' in new_config:
            self.enable_adaptive_protocol = new_config['enable_adaptive_protocol']


def create_enhanced_stamp(base_model, args):
    """
    创建增强版STAMP模型的工厂函数
    
    Args:
        base_model: 基础STAMP模型
        args: 配置参数
        
    Returns:
        enhanced_model: 增强版STAMP模型
    """
    return EnhancedSTAMP(base_model, args)
