import torch
import sys

def check_cuda():
    print("=== CUDA 可用性检查 ===")
    
    # 检查PyTorch是否支持CUDA
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA是否可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        
        # 显示每个GPU的信息
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
        
        # 当前设备
        current_device = torch.cuda.current_device()
        print(f"当前使用的GPU: {current_device}")
        
        # 测试GPU计算
        try:
            x = torch.rand(1000, 1000).cuda()
            y = torch.rand(1000, 1000).cuda()
            z = torch.mm(x, y)
            print("✅ GPU计算测试成功")
            
            # 显示GPU内存使用
            memory_allocated = torch.cuda.memory_allocated() / 1024**2
            memory_cached = torch.cuda.memory_reserved() / 1024**2
            print(f"GPU内存已分配: {memory_allocated:.1f} MB")
            print(f"GPU内存已缓存: {memory_cached:.1f} MB")
            
        except Exception as e:
            print(f"❌ GPU计算测试失败: {e}")
            return False
            
        return True
    else:
        print("❌ CUDA不可用")
        print("可能的原因:")
        print("1. 没有安装CUDA驱动")
        print("2. PyTorch不支持CUDA")
        print("3. GPU驱动有问题")
        return False

if __name__ == "__main__":
    success = check_cuda()
    sys.exit(0 if success else 1)