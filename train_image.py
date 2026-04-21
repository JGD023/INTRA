import argparse
import math
import os
import random
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn, optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

# 导入自定义模块
from src.models.image_model import DMCI 
from src.datasets.image_dataset import ImageFolder 

# -----------------------------------------------------------
# 1. 损失函数 (支持动态 Lambda 传入)
# -----------------------------------------------------------
class RateDistortionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, output, target, lmbda):
        N, _, H, W = target.size()
        num_pixels = N * H * W
        out = {}
        bpp_total = 0
        for name, likelihoods in output["likelihoods"].items():
            # 这里的 likelihoods 是模型估算的概率
            bpp = torch.sum(-torch.log2(torch.clamp(likelihoods, 1e-9, 1.0))) / num_pixels
            out[f"bpp_{name}"] = bpp
            bpp_total += bpp
        
        out["bpp_loss"] = bpp_total
        out["mse_loss"] = self.mse(output["x_hat"], target)
        
        # 核心：使用当前 QP 对应的 lmbda 进行加权
        # 255**2 用于将 MSE 映射回原始像素值的量级（如果模型输出是 0-1）
        out["loss"] = lmbda * (255 ** 2) * out["mse_loss"] + out["bpp_loss"]
        return out

# -----------------------------------------------------------
# 2. 训练与测试函数
# -----------------------------------------------------------
def train_one_epoch(model, criterion, train_dataloader, optimizer, epoch, rank, writer):
    model.train()
    # 定义 8 个 QP 对应的 Lambda 映射表 (由低码率到高码率)
    # 这些值通常根据经验设定，确保能覆盖所需的比特率范围
    lmbda_list = [0.0018, 0.0035, 0.0067, 0.0130, 0.0250, 0.0483, 0.0932, 0.1800]
    
    train_dataloader.sampler.set_epoch(epoch)
    for i, d in enumerate(train_dataloader):
        d = d.to(rank)
        optimizer.zero_grad()
        
        # 随机选择一个码率点
        qp_index = random.randint(0, 7)
        curr_lmbda = lmbda_list[qp_index]
        
        # 转换为 Tensor 传入模型
        qp_tensor = torch.tensor([qp_index], device=d.device)
        
        out_net = model(d, qp_tensor)
        # 传入当前 QP 对应的 lambda
        out_criterion = criterion(out_net, d, curr_lmbda)
        
        out_criterion["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        if rank == 0 and i % 50 == 0:
            step = epoch * len(train_dataloader) + i
            writer.add_scalar('Train/Loss', out_criterion["loss"].item(), step)
            writer.add_scalar('Train/Bpp', out_criterion["bpp_loss"].item(), step)
            writer.add_scalar('Train/MSE', out_criterion["mse_loss"].item(), step)
            print(f"Epoch {epoch} [{i}/{len(train_dataloader)}] | QP: {qp_index} | Lmbda: {curr_lmbda:.4f} | Loss: {out_criterion['loss'].item():.4f} | Bpp: {out_criterion['bpp_loss'].item():.4f}")

def test_epoch(epoch, test_dataloader, model, criterion, rank, writer):
    model.eval()
    device = torch.device(f"cuda:{rank}")
    # 测试时可以固定测试中间码率（QP=4）或遍历所有 QP
    # 这里为了速度，我们只监控中间码率点的收敛情况
    test_qp = 4
    lmbda_list = [0.0018, 0.0035, 0.0067, 0.0130, 0.0250, 0.0483, 0.0932, 0.1800]
    curr_lmbda = lmbda_list[test_qp]

    mse_sum, bpp_sum, count = torch.zeros(1).to(device), torch.zeros(1).to(device), torch.zeros(1).to(device)
    
    with torch.no_grad():
        for d in test_dataloader:
            d = d.to(device)
            qp_tensor = torch.tensor([test_qp], device=device)
            out_net = model(d, qp_tensor)
            out_criterion = criterion(out_net, d, curr_lmbda)
            mse_sum += out_criterion["mse_loss"]
            bpp_sum += out_criterion["bpp_loss"]
            count += 1

    dist.all_reduce(mse_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(bpp_sum, op=dist.ReduceOp.SUM)
    dist.all_reduce(count, op=dist.ReduceOp.SUM)

    if rank == 0:
        avg_mse = mse_sum.item() / count.item()
        avg_bpp = bpp_sum.item() / count.item()
        psnr = 10 * math.log10(1 / (avg_mse + 1e-9))
        print(f"Test Epoch {epoch} | PSNR(QP{test_qp}): {psnr:.2f} | Bpp: {avg_bpp:.4f}")
        writer.add_scalar('Test/PSNR', psnr, epoch)
        writer.add_scalar('Test/Bpp', avg_bpp, epoch)

# -----------------------------------------------------------
# 3. DDP 工作进程逻辑
# -----------------------------------------------------------
def setup(rank, world_size, port):
    os.environ['MASTER_ADDR'], os.environ['MASTER_PORT'] = 'localhost', port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def main_worker(rank, world_size, args):
    setup(rank, world_size, args.port)
    torch.cuda.set_device(rank)
    if rank != 0: sys.stdout = open(os.devnull, 'w') 

    writer = SummaryWriter(args.save_dir) if rank == 0 else None
    
    # 数据增强
    train_trans = transforms.Compose([transforms.RandomCrop((256, 256)), transforms.ToTensor()])
    test_trans = transforms.Compose([transforms.ToTensor()])

    train_set = ImageFolder(args.train_dataset, transform=train_trans, split="")
    test_set = ImageFolder(args.test_dataset, transform=test_trans, split="")
    
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=DistributedSampler(train_set, world_size, rank), num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=1, sampler=DistributedSampler(test_set, world_size, rank, shuffle=False), num_workers=2)

    net = DMCI(N=256, z_channel=128).to(rank)
    net = DDP(net, device_ids=[rank], find_unused_parameters=False)
    
    # 确保 q_scale_enc/dec 被包含在优化器中
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    criterion = RateDistortionLoss()

    start_epoch = 0
    checkpoint_path = os.path.join(args.save_dir, "latest_checkpoint.pth.tar")
    
    # 加载逻辑
    if os.path.exists(checkpoint_path):
        if rank == 0: print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=f"cuda:{rank}", weights_only=False)
        
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            net.module.load_state_dict(checkpoint['state_dict'])
            if 'optimizer' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint.get('epoch', 0)
        else:
            net.module.load_state_dict(checkpoint)
            if rank == 0: print("Loaded raw weights. Starting from Epoch 0.")

    # 训练循环
    for epoch in range(start_epoch, args.epochs):
        train_one_epoch(net, criterion, train_loader, optimizer, epoch, rank, writer)
        test_epoch(epoch, test_loader, net, criterion, rank, writer)
        
        if rank == 0:
            state = {
                'epoch': epoch + 1, 
                'state_dict': net.module.state_dict(), 
                'optimizer': optimizer.state_dict()
            }
            torch.save(state, checkpoint_path) 
            if (epoch + 1) % 20 == 0: 
                torch.save(state, os.path.join(args.save_dir, f"epoch_{epoch+1}.pth.tar"))

    if rank == 0: writer.close()
    dist.destroy_process_group()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dataset', type=str, required=True)
    parser.add_argument('--test_dataset', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default='experiments/rt_v1')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--gpu_num', type=int, default=None)
    parser.add_argument('--port', type=str, default='12356')
    args = parser.parse_args()

    if not os.path.exists(args.save_dir): 
        os.makedirs(args.save_dir, exist_ok=True)
        
    world_size = args.gpu_num if args.gpu_num else torch.cuda.device_count()
    mp.spawn(main_worker, nprocs=world_size, args=(world_size, args), join=True)

if __name__ == "__main__":
    main()