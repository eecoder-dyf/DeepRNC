import os
import sys
import torch
import torch.nn.functional as F
import shutil
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import torch.nn as nn
import math
import numpy as np
from compressai.utils.eval_model.__main__ import psnr
from compressai.optimizers import net_aux_optimizer
import subprocess
import torch.distributed as dist
from pathlib import Path
from torchvision.utils import save_image
import kornia
import zipfile

class AverageMeter:
    """Compute running average."""
    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def reduce_tensor(self, rank):
        if not torch.is_tensor(self.sum):
            self.sum = torch.tensor(self.sum).to(rank)
        self.count = torch.tensor(self.count).to(rank)
        dist.all_reduce(self.count, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.sum, op=dist.ReduceOp.SUM)
        self.avg = self.sum / self.count


class RateDistortionLoss_MM(nn.Module):
    def __init__(self, lmbda=1e-2, no_bpp=False, lambda2=1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda
        self.no_bpp = no_bpp
        self.lambda2 = lambda2

    def forward(self, output, target1, target2):
        if self.no_bpp:
            return self.distortion_loss(output, target1, target2)
        N, _, H, W = target1.shape
        out = {}
        num_pixels = N * H * W

        bpps = self.compute_bpp(output)
        out["bpp_loss"] = sum(bpps[name] for name in output["likelihoods"].keys())
        out['mse_loss'] = self.mse(output['x1_hat'], target1) + self.mse(output['x2_hat'], target2)
        out['loss'] = self.lmbda * 255 ** 2 * out['mse_loss'] + out['bpp_loss']

        return out

    def distortion_loss(self, output, target1, target2):
        N, _, H, W = target1.shape
        num_pixels = N * H * W

        mse_loss = self.mse(output['x1_hat'], target1) + self.mse(output['x2_hat'], target2)
        mse_loss = mse_loss * 255 ** 2 * self.lmbda
        return mse_loss
    
    def total_bpp(self, output, target1, target2):
        N, _, H, W = target1.shape
        num_pixels = N * H * W

        bpp_loss = sum(
            (torch.log(likelihoods).sum() / (-math.log(2) * num_pixels))
            for likelihoods in output["likelihoods"].values()
        )
        return bpp_loss

    def compute_bpp(self, output):
        N, _, H, W = output['x1_hat'].shape
        num_pixels = N * H * W

        bpps = {}
        for name in output["likelihoods"].keys():
            bpps[name] = torch.log(output["likelihoods"][name]).sum() / (-math.log(2) * num_pixels)
            if 'c' in name:
                bpps[name] = bpps[name] * self.lambda2

        return bpps

class TestPadding(object):
    def __init__(self, h, w, p=64):
        self.h = h
        self.w = w
        self.new_h = (h + p - 1) // p * p
        self.new_w = (w + p - 1) // p * p
        self.padding_left = (self.new_w - w) // 2
        self.padding_right = self.new_w - w - self.padding_left
        self.padding_top = (self.new_h - h) // 2
        self.padding_bottom = self.new_h - h - self.padding_top

    def padding(self, x):
        return F.pad(
            x,
            (self.padding_left, self.padding_right, self.padding_top, self.padding_bottom),
            mode="constant",
            value=0,
        )

    def repadding(self, x):
        return F.pad(x, (-self.padding_left, -self.padding_right, -self.padding_top, -self.padding_bottom))

def save_checkpoint(state, is_best, filename='checkpoint_best_loss.pth.tar'):
    if is_best:
        if os.path.exists(filename):
            shutil.copy(filename, filename+'.copy') # 做好备份，防止写盘时突然断开导致模型文件损坏
        torch.save(state, filename)
        if os.path.exists(filename +".copy"):
            os.remove(filename+".copy")

def configure_optimizers(net, args):
    """Separate parameters for the main optimizer and the auxiliary optimizer.
    Return two optimizers"""
    conf = {
        "net": {"type": "Adam", "lr": args.learning_rate},
        "aux": {"type": "Adam", "lr": args.aux_learning_rate},
    }
    optimizer = net_aux_optimizer(net, conf)
    return optimizer["net"], optimizer["aux"]

class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)
        
def cal_psnr(input, target):
    mse = nn.functional.mse_loss(input, target)
    return 10 * math.log10(1/mse)

def backup_git_repository(repository_path, output_path): # 用于备份代码
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)

    # 获取当前分支的名称
    current_branch = subprocess.check_output(['git', '-C', repository_path, 'rev-parse', '--abbrev-ref', 'HEAD']).strip().decode('utf-8')
    result = subprocess.run(['git', 'ls-files'], cwd=repository_path, stdout=subprocess.PIPE, text=True)
    files = result.stdout.splitlines()

    # 创建压缩归档文件（.zip 格式），包含所有被跟踪的文件
    archive_filename = os.path.join(output_path, f'{current_branch}_backup.zip')
    with zipfile.ZipFile(archive_filename, 'w') as zipf:
        for file in files:
            zipf.write(os.path.join(repository_path, file), file)

    print(f'Backup created at: {archive_filename}')

def load_checkpoint_partially(net, state_dict):
    net_state_dict = net.state_dict()
    pretrained_dict = {k: v for k, v in state_dict.items() if k in net_state_dict and v.size() == net_state_dict[k].size()}
    net_state_dict.update(pretrained_dict)
    net.load_state_dict(net_state_dict)
    return net, pretrained_dict

def compute_param_and_flops(net):
    from copy import deepcopy
    from thop import profile
    from thop import clever_format
    net1 = deepcopy(net)
    input1 = torch.randn(1, 3, 512, 512)
    input2 = torch.randn(1, 3, 512, 512)
    flops, params = profile(net1, inputs=(input1, input2))
    flops, params = clever_format([flops, params], "%.3f")
    print(f"FLOPs: {flops}, Parameters: {params}, input_size: {input1.size()}")
    del net1, input1, input2
    return flops, params

def load_pretrained_ckpt(net, modelname, metric='mse', quality=6):
    from compressai.utils.eval_model.__main__ import load_pretrained
    pretrained_class = load_pretrained(modelname, metric=metric, quality=quality)
    net.g_a_1.g_a.load_state_dict(pretrained_class.g_a.state_dict(), strict=True)  
    net.g_a_2.g_a.load_state_dict(pretrained_class.g_a.state_dict(), strict=True)
    net.g_a_3.g_a.load_state_dict(pretrained_class.g_a.state_dict(), strict=True)
    net.g_s_1.g_s.load_state_dict(pretrained_class.g_s.state_dict(), strict=True)
    net.g_s_2.g_s.load_state_dict(pretrained_class.g_s.state_dict(), strict=True)
    net.g_s_3.g_s.load_state_dict(pretrained_class.g_s.state_dict(), strict=True)
    net.h_a_1.h_a.load_state_dict(pretrained_class.h_a.state_dict(), strict=True)
    net.h_a_2.h_a.load_state_dict(pretrained_class.h_a.state_dict(), strict=True)
    net.h_a_3.h_a.load_state_dict(pretrained_class.h_a.state_dict(), strict=True)
    net.h_s_1.h_s.load_state_dict(pretrained_class.h_s.state_dict(), strict=True) 
    net.h_s_2.h_s.load_state_dict(pretrained_class.h_s.state_dict(), strict=True)
    net.h_s_3.h_s.load_state_dict(pretrained_class.h_s.state_dict(), strict=True)
    del pretrained_class
    return net

def remove_module_dict(state_dict):
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            k = key.replace("module.", "")
        else:
            k = key
        new_state_dict[k] = state_dict[key]
    return new_state_dict

def save_feature(tensor, source_path, target_path, folder_name=None):
    source_path = Path(source_path)
    name = source_path.name
    if folder_name:
        target_path = Path(target_path) / folder_name
    else:
        modality = source_path.parent.name
        target_path = Path(target_path) / modality
    target_path.mkdir(parents=True, exist_ok=True)
    save_name = (target_path / name).with_suffix('.png')
    tensor = tensor[:,0,:,:] * 1/3 + tensor[:,1,:,:] * 1/3 + tensor[:,2,:,:] * 1/3  
    ndarr = tensor.mul(65535).add_(0.5).clamp_(0, 65535).permute(1,2,0).to('cpu').numpy().astype(np.uint16)
    img = Image.fromarray(ndarr, 'I;16')
    img.save(save_name)

def save_picture(tensor, source_path, target_path, folder_name=None, normalize=False):
    if normalize:
        tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min())
        tensor = kornia.enhance.equalize(tensor)
        if tensor.shape[1] == 3:
            tensor = kornia.color.rgb_to_grayscale(tensor)
    source_path = Path(source_path)
    name = source_path.name
    if folder_name:
        target_path = Path(target_path) / folder_name
    else:
        modality = source_path.parent.name
        target_path = Path(target_path) / modality
    target_path.mkdir(parents=True, exist_ok=True)
    save_name = (target_path / name).with_suffix('.png')
    save_image(tensor.squeeze(dim=0), save_name)

def compute_iqa(metric, org: torch.Tensor, rec: torch.Tensor, max_val: int = 255):
    org = (org * max_val).clamp(0, max_val).round() / max_val
    rec = (rec * max_val).clamp(0, max_val).round() / max_val
    if rec.size(1) == 1:
        rec = rec.repeat(1, 3, 1, 1)
        org = org.repeat(1, 3, 1, 1)
    iqa = metric(org, rec)
    return iqa.item()