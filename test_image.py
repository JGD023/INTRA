import os
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# 导入你的模型定义
from src.models.image_model import DMCI
from src.datasets.image_dataset import ImageFolder

def compute_psnr(a, b):
    mse = torch.mean((a - b)**2).item()
    if mse == 0:
        return 100
    return 10 * math.log10(1.0 / mse)

@torch.no_grad()
def evaluate_rd_curve(model, test_loader, device):
    model.eval()
    qp_num = model.get_qp_num()  # 应该是 8
    rd_results = []

    print(f"{'QP':<5} | {'PSNR (dB)':<10} | {'Bpp':<10}")
    print("-" * 35)

    for qp in range(qp_num):
        psnr_list = []
        bpp_list = []
        
        # 【关键修改 1】：将 qp 转换为 Tensor，并显式指定设备
        # 配合修改后的 entropy_models.py，这样可以避免 build_indexes 时的设备冲突 (CPU/GPU)
        curr_qp = torch.tensor([qp], dtype=torch.long).to(device)
        
        for i, d in enumerate(test_loader):
            d = d.to(device)
            
            # 【关键修改 2】：调用模型时传入 curr_qp (Tensor)
            # 配合修改后的 common_model.py (内部 q 设为 1.0)，此时模型完全受此 qp 参数控制
            out_net = model(d, curr_qp)
            
            # 1. 计算 PSNR
            x_hat = torch.clamp(out_net["x_hat"], 0, 1)
            psnr = compute_psnr(d, x_hat)
            psnr_list.append(psnr)
            
            # 2. 计算 Bpp (基于似然值估算)
            N, _, H, W = d.size()
            num_pixels = N * H * W
            bpp_total = 0
            for likelihoods in out_net["likelihoods"].values():
                # 确保 likelihood 不为 0，防止 log2 产生负无穷
                bpp_total += torch.sum(-torch.log2(torch.clamp(likelihoods, 1e-9, 1.0))) / num_pixels
            bpp_list.append(bpp_total.item())

        avg_psnr = np.mean(psnr_list)
        avg_bpp = np.mean(bpp_list)
        rd_results.append({'qp': qp, 'psnr': avg_psnr, 'bpp': avg_bpp})
        
        print(f"{qp:<5} | {avg_psnr:<10.2f} | {avg_bpp:<10.4f}")

    return rd_results

def main():
    # 配置参数
    checkpoint_path = "./experiments/rt_v1/latest_checkpoint.pth.tar"
    test_dataset_path = "/data0/dataset/Kodak"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 加载模型
    net = DMCI(N=256, z_channel=128).to(device)
    
    # 2. 加载权重
    if os.path.exists(checkpoint_path):
        # 使用 weights_only=False 以兼容旧版 checkpoint 格式
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'state_dict' in checkpoint:
            net.load_state_dict(checkpoint['state_dict'])
        else:
            net.load_state_dict(checkpoint)
        print(f"Loaded model from {checkpoint_path}")
        
        # 【重要调试】：打印 q_scale_enc 的值
        # 如果这里打印出来的 8 个均值非常接近（比如都是 1.0 左右），
        # 说明 Checkpoint 并没有学到多码率特征，你需要重新训练或检查训练脚本。
        print("\n--- Debug: Checking Rate Control Parameters ---")
        for i in range(net.get_qp_num()):
            scale_mean = net.q_scale_enc[i].mean().item()
            print(f"QP {i} enc_scale mean: {scale_mean:.6f}")
        print("----------------------------------------------\n")
        
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")

    # 3. 准备数据集 (Kodak 通常不需要随机裁剪，直接 ToTensor)
    test_transforms = transforms.Compose([transforms.ToTensor()])
    # 注意：请确保 ImageFolder 路径下直接存放图片，或根据你的 ImageFolder 实现调整 split 参数
    test_set = ImageFolder(test_dataset_path, transform=test_transforms, split="")
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

    # 4. 运行评估
    if len(test_set) == 0:
        print(f"Error: No images found in {test_dataset_path}")
        return

    results = evaluate_rd_curve(net, test_loader, device)

    # 5. 打印最终结果（方便直接复制到绘图脚本）
    print("\nFinal RD Data for Plotting:")
    # 转换为普通 python 列表并四舍五入
    bpp_final = [round(float(r['bpp']), 4) for r in results]
    psnr_final = [round(float(r['psnr']), 2) for r in results]
    
    print(f"Bpp = {bpp_final}")
    print(f"PSNR = {psnr_final}")

if __name__ == "__main__":
    main()