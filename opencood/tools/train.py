# -*- coding: utf-8 -*-
# Author: Yifan Lu <yifan_lu@sjtu.edu.cn>
# License: TDG-Attribution-NonCommercial-NoDistrib

# Modifications by Xiangbo Gao <xiangbogaobarry@gmail.com>
# New License for modifications: MIT License


import random
import torch

# 设置随机种子，确保实验可重复性
# Setting random seeds for reproducibility
random.seed(3)
torch.manual_seed(3)
torch.cuda.manual_seed(3)
torch.cuda.manual_seed_all(3)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# 用于计算模型FLOP（浮点运算次数）的工具，在opt.flop_count=True时使用
# from fvcore.nn import FlopCountAnalysis
# from fvcore.nn import flop_count_table


import argparse
import os
import statistics


from torch.utils.data import DataLoader, Subset
from tensorboardX import SummaryWriter

import opencood.hypes_yaml.yaml_utils as yaml_utils
from opencood.tools import train_utils
from opencood.data_utils.datasets import build_dataset

from icecream import ic


def train_parser():
    """
    解析命令行参数
    
    Returns:
        opt: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument("--hypes_yaml", "-y", type=str, required=True, help="数据生成配置YAML文件路径")
    parser.add_argument("--model_dir", default="", help="继续训练的模型路径")
    parser.add_argument("--fusion_method", "-f", default="intermediate", help="传递给推理阶段的融合方法")
    parser.add_argument("--flop_count", action="store_true", help="是否启用FLOP计数分析")
    opt = parser.parse_args()
    return opt


def main():
    # 解析命令行参数
    opt = train_parser()
    # 加载配置文件
    hypes = yaml_utils.load_yaml(opt.hypes_yaml, opt)

    print("Dataset Building")
    # 构建训练和验证数据集
    opencood_train_dataset = build_dataset(hypes, visualize=False, train=True)
    opencood_validate_dataset = build_dataset(hypes, visualize=False, train=False)

    # 创建训练数据加载器
    train_loader = DataLoader(
        opencood_train_dataset,
        batch_size=hypes["train_params"]["batch_size"],
        num_workers=16,  # 设置数据加载的并行线程数
        collate_fn=opencood_train_dataset.collate_batch_train,  # 自定义批处理函数
        shuffle=True,  # 随机打乱数据
        pin_memory=False,  # 不使用锁页内存
        drop_last=True,  # 丢弃最后不完整的批次
        prefetch_factor=1,  # 预取因子
    )
    
    # 创建验证数据加载器
    val_loader = DataLoader(
        opencood_validate_dataset,
        batch_size=hypes["train_params"]["batch_size"],
        num_workers=16,
        collate_fn=opencood_train_dataset.collate_batch_train,
        shuffle=True,
        pin_memory=False,
        drop_last=True,
        prefetch_factor=1,
    )

    print("Creating Model")
    # 创建模型
    model = train_utils.create_model(hypes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 记录最低验证损失的检查点
    lowest_val_loss = 1e5
    lowest_val_epoch = -1

    # 定义损失函数
    criterion = train_utils.create_loss(hypes)

    # 设置优化器
    optimizer = train_utils.setup_optimizer(hypes, model)
    
    # 如果要从最后一个检查点继续训练
    if opt.model_dir:
        saved_path = opt.model_dir
        init_epoch, model = train_utils.load_saved_model(saved_path, model)
        lowest_val_epoch = init_epoch
        scheduler = train_utils.setup_lr_schedular(
            hypes, optimizer, init_epoch=init_epoch, n_iter_per_epoch=len(train_loader)
        )
        print(f"resume from {init_epoch} epoch.")

    else:
        init_epoch = 0
        # 如果从头开始训练，需要创建一个文件夹来保存模型
        saved_path = train_utils.setup_train(hypes)
        scheduler = train_utils.setup_lr_schedular(hypes, optimizer)

    # 将模型移动到GPU（如果可用）
    if torch.cuda.is_available():
        model.to(device)

    # 记录训练过程（使用TensorBoard）
    writer = SummaryWriter(saved_path)

    print("Training start")
    epoches = hypes["train_params"]["epoches"]
    supervise_single_flag = (
        False if not hasattr(opencood_train_dataset, "supervise_single") else opencood_train_dataset.supervise_single
    )
    # used to help schedule learning rate

    for epoch in [0] if opt.flop_count else range(init_epoch, max(epoches, init_epoch)):
        for param_group in optimizer.param_groups:
            print("learning rate %f" % param_group["lr"])
        # the model will be evaluation mode during validation
        model.train()
        try:  # heter_model stage2
            model.model_train_init()
        except:
            print("No model_train_init function")
        total_flops_sum = 0
        grad_flops_sum = 0
        for i, batch_data in enumerate(train_loader):
            # 跳过空批次或无物体的批次
            if batch_data is None or (
                "object_bbx_mask" in batch_data["ego"] and batch_data["ego"]["object_bbx_mask"].sum() == 0
            ):
                continue
            # 清除梯度
            model.zero_grad()
            optimizer.zero_grad()
            # 将数据移动到指定设备（CPU/GPU）
            batch_data = train_utils.to_device(batch_data, device)
            batch_data["ego"]["epoch"] = epoch

            # FLOP计数分析（如果启用）
            if opt.flop_count:
                flops = FlopCountAnalysis(model, batch_data["ego"])
                flops_counter = flops.by_module()
                for key, value in flops_counter.items():

                    if getattr(model, key, None) is not None:
                        requires_grad = False
                        for param in getattr(model, key).parameters():
                            if param.requires_grad == True:
                                requires_grad = True
                        if requires_grad:
                            grad_flops_sum += value
                        total_flops_sum += value
                print(i, "/", len(train_loader), "Grad FLOPS: ", grad_flops_sum)
                print(i, "/", len(train_loader), "Total FLOPS: ", total_flops_sum)
                del flops
                torch.cuda.empty_cache()
                continue

                # flop_count_table(flops)
                
            # 前向传播
            ouput_dict = model(batch_data["ego"])
            # 计算损失
            final_loss = criterion(ouput_dict, batch_data["ego"]["label_dict"])
            # if i % 100 == 0:
            criterion.logging(epoch, i, len(train_loader), writer)

            # 如果启用了单车辆监督
            if supervise_single_flag:
                final_loss += criterion(ouput_dict, batch_data["ego"]["label_dict_single"], suffix="_single") * hypes[
                    "train_params"
                ].get("single_weight", 1)
                # if i % 100 == 0:
                criterion.logging(epoch, i, len(train_loader), writer, suffix="_single")

            # 反向传播
            final_loss.backward()
            # 更新参数
            optimizer.step()

        if opt.flop_count:
            print("Total FLOPS: ", total_flops_sum)
            return

            # torch.cuda.empty_cache()  # it will destroy memory buffer

        if epoch % hypes["train_params"]["save_freq"] == 0:
            torch.save(model.state_dict(), os.path.join(saved_path, "net_epoch%d.pth" % (epoch + 1)))

        if epoch % hypes["train_params"]["eval_freq"] == 0:
            valid_ave_loss = []

            with torch.no_grad():
                for i, batch_data in enumerate(val_loader):
                    if batch_data is None:
                        continue
                    model.zero_grad()
                    optimizer.zero_grad()
                    model.eval()

                    batch_data = train_utils.to_device(batch_data, device)
                    batch_data["ego"]["epoch"] = epoch
                    ouput_dict = model(batch_data["ego"])

                    final_loss = criterion(ouput_dict, batch_data["ego"]["label_dict"])
                    # print(f'val loss {final_loss:.3f}')
                    criterion.logging(epoch, i, len(val_loader), writer)
                    valid_ave_loss.append(final_loss.item())

            valid_ave_loss = statistics.mean(valid_ave_loss)
            print("At epoch %d, the validation loss is %f" % (epoch, valid_ave_loss))
            writer.add_scalar("Validate_Loss", valid_ave_loss, epoch)

            # 保存验证损失最低的模型
            if valid_ave_loss < lowest_val_loss:
                lowest_val_loss = valid_ave_loss
                torch.save(model.state_dict(), os.path.join(saved_path, "net_epoch_bestval_at%d.pth" % (epoch + 1)))
                if lowest_val_epoch != -1 and os.path.exists(
                    os.path.join(saved_path, "net_epoch_bestval_at%d.pth" % (lowest_val_epoch))
                ):
                    os.remove(os.path.join(saved_path, "net_epoch_bestval_at%d.pth" % (lowest_val_epoch)))
                lowest_val_epoch = epoch + 1

        # 更新学习率
        scheduler.step(epoch)

        # 数据集重新初始化
        opencood_train_dataset.reinitialize()

    print("Training Finished, checkpoints saved to %s" % saved_path)
    if opt.flop_count:
        print("Total FLOPS: ", total_flops_sum)
        return

    # 注释掉的代码：在训练结束后立即运行推理
    # run_test = True
    # if run_test:
    #     fusion_method = opt.fusion_method
    #     cmd = f"python opencood/tools/inference_heter_task.py --model_dir {saved_path} --fusion_method {fusion_method}"
    #     print(f"Running command: {cmd}")
    #     os.system(cmd)


if __name__ == "__main__":
    main()
