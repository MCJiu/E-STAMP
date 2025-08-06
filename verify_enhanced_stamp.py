#!/usr/bin/env python3
"""
Enhanced STAMP 功能验证脚本
验证所有增强模块是否正确安装和配置
"""

import os
import sys
import importlib
import traceback
from pathlib import Path

# 添加项目路径
sys.path.append('.')
sys.path.append('./opencood')

def test_imports():
    """测试所有增强模块的导入"""
    print("🔍 测试模块导入...")
    
    tests = [
        ("智能协作模块", "opencood.models.collaboration.smart_collaboration", "SmartCollaborationModule"),
        ("信息容量模块", "opencood.models.protocol_selection.information_capacity", "InformationCapacityEvaluator"),
        ("追踪系统", "opencood.tracking.tracking_system", "TrackingSystem"),
        ("SORT追踪器", "opencood.tracking.sort_tracker", "SortTracker"),
        ("卡尔曼追踪器", "opencood.tracking.kalman_tracker", "KalmanTracker"),
        ("追踪评估器", "opencood.tracking.evaluation.tracking_evaluator", "TrackingEvaluator"),
        ("增强STAMP", "opencood.models.enhanced_stamp", "create_enhanced_stamp"),
    ]
    
    results = []
    for name, module_name, class_name in tests:
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
            print(f"  ✅ {name}: {module_name}.{class_name}")
            results.append((name, True, None))
        except Exception as e:
            print(f"  ❌ {name}: {e}")
            results.append((name, False, str(e)))
    
    return results

def test_file_structure():
    """测试文件结构完整性"""
    print("\n📁 测试文件结构...")
    
    required_files = [
        "opencood/models/collaboration/smart_collaboration.py",
        "opencood/models/protocol_selection/information_capacity.py",
        "opencood/tracking/__init__.py",
        "opencood/tracking/base_tracker.py",
        "opencood/tracking/sort_tracker.py",
        "opencood/tracking/kalman_tracker.py",
        "opencood/tracking/tracking_system.py",
        "opencood/tracking/evaluation/__init__.py",
        "opencood/tracking/evaluation/tracking_evaluator.py",
        "opencood/models/enhanced_stamp.py",
        "opencood/tools/inference_enhanced_complete.py",
        "opencood/tools/evaluate_enhanced.py",
        "bash_files/train_v2v4real_enhanced.sh",
        "bash_files/run_tracking_inference_enhanced.sh",
        "ENHANCED_STAMP_GUIDE.md"
    ]
    
    missing_files = []
    for file_path in required_files:
        if os.path.exists(file_path):
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            missing_files.append(file_path)
    
    return missing_files

def test_functionality():
    """测试基本功能"""
    print("\n⚙️  测试基本功能...")
    
    try:
        # 测试智能协作模块
        from opencood.models.collaboration.smart_collaboration import SmartCollaborationModule
        collab = SmartCollaborationModule(confidence_threshold=0.7)
        print("  ✅ 智能协作模块实例化成功")
    except Exception as e:
        print(f"  ❌ 智能协作模块测试失败: {e}")
    
    try:
        # 测试信息容量模块
        from opencood.models.protocol_selection.information_capacity import InformationCapacityEvaluator
        evaluator = InformationCapacityEvaluator()
        print("  ✅ 信息容量模块实例化成功")
    except Exception as e:
        print(f"  ❌ 信息容量模块测试失败: {e}")
    
    try:
        # 测试追踪系统
        from opencood.tracking.tracking_system import TrackingSystem
        tracker_cfg = {'type': 'sort', 'args': {'max_age': 3, 'min_hits': 3}}
        tracker = TrackingSystem(tracker_cfg)
        print("  ✅ 追踪系统实例化成功")
    except Exception as e:
        print(f"  ❌ 追踪系统测试失败: {e}")

def test_scripts_executable():
    """测试脚本可执行性"""
    print("\n🔧 测试脚本可执行性...")
    
    scripts = [
        "bash_files/train_v2v4real_enhanced.sh",
        "bash_files/run_tracking_inference_enhanced.sh",
        "opencood/tools/evaluate_enhanced.py",
        "opencood/tools/inference_enhanced_complete.py"
    ]
    
    for script in scripts:
        if os.path.exists(script):
            if os.access(script, os.X_OK):
                print(f"  ✅ {script} (可执行)")
            else:
                print(f"  ⚠️  {script} (需要设置执行权限)")
        else:
            print(f"  ❌ {script} (文件不存在)")

def generate_verification_report():
    """生成验证报告"""
    import time
    
    print("\n📋 生成验证报告...")
    
    # 运行所有测试
    import_results = test_imports()
    missing_files = test_file_structure()
    test_functionality()
    test_scripts_executable()
    
    # 生成报告
    report_path = "enhanced_stamp_verification_report.md"
    with open(report_path, 'w') as f:
        f.write("# Enhanced STAMP 验证报告\n\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## 模块导入测试\n\n")
        for name, success, error in import_results:
            status = "✅ 通过" if success else f"❌ 失败: {error}"
            f.write(f"- **{name}**: {status}\n")
        
        f.write("\n## 文件结构检查\n\n")
        if not missing_files:
            f.write("✅ 所有必需文件都存在\n")
        else:
            f.write("❌ 缺少以下文件:\n")
            for file in missing_files:
                f.write(f"- {file}\n")
        
        f.write("\n## 总结\n\n")
        success_count = sum(1 for _, success, _ in import_results if success)
        total_count = len(import_results)
        f.write(f"- 模块导入: {success_count}/{total_count} 成功\n")
        f.write(f"- 文件完整性: {'完整' if not missing_files else f'缺少{len(missing_files)}个文件'}\n")
        
        if success_count == total_count and not missing_files:
            f.write("\n🎉 **Enhanced STAMP 已成功安装和配置！**\n")
            f.write("\n可以开始使用以下命令:\n")
            f.write("```bash\n")
            f.write("# 训练增强模型\n")
            f.write("bash bash_files/train_v2v4real_enhanced.sh\n\n")
            f.write("# 运行增强推理\n")
            f.write("bash bash_files/run_tracking_inference_enhanced.sh\n\n")
            f.write("# 评估增强效果\n")
            f.write("python opencood/tools/evaluate_enhanced.py --results_dir path/to/results\n")
            f.write("```\n")
        else:
            f.write("\n⚠️  **需要修复以上问题才能正常使用Enhanced STAMP**\n")
    
    print(f"📄 验证报告已保存到: {report_path}")

def main():
    """主函数"""
    print("=" * 60)
    print("🚀 Enhanced STAMP 功能验证")
    print("=" * 60)
    
    try:
        generate_verification_report()
        
        print("\n" + "=" * 60)
        print("✅ 验证完成！")
        print("📄 详细报告: enhanced_stamp_verification_report.md")
        print("📖 使用指南: ENHANCED_STAMP_GUIDE.md")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 验证过程中出现错误: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
