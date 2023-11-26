import os
import sys
import torch
from utils import *
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
from .tools import *
from compressai.utils.eval_model.__main__ import compute_metrics
import time

def train_epoch(epoch, dataloader, model, criterion, optimizer, aux_optimizer=None):
    device = next(model.parameters()).device
    model.train()
    Loss = AverageMeter()
    AUX_Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120)
    for i, d in loop:
        d1, d2 = d[0], d[1]
        x1 = d1['data'].to(device)
        x2 = d2['data'].to(device)
        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        out_net = model(x1, x2)

        out_criterion = criterion(out_net, x1, x2)
        out_criterion['loss'].backward()
        optimizer.step()

        aux_loss = model.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        Loss.update(out_criterion['loss'])
        AUX_Loss.update(aux_loss)
        MSE_Loss.update(out_criterion['mse_loss'])
        BPP_Loss.update(out_criterion['bpp_loss'])
        disp_dict = {
            'loss': f'{Loss.avg:.3f}',
            'bpp_loss': f'{BPP_Loss.avg:.3f}',
            'mse_loss': f'{MSE_Loss.avg:.3f}',
            'aux_loss': f'{AUX_Loss.avg:.0f}',
        }
        loop.set_description(f"Epoch {epoch}")
        loop.set_postfix(disp_dict)
    return Loss.avg

def test_epoch(epoch, dataloader, model, criterion):
    device = next(model.parameters()).device
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    with torch.no_grad():
        for i, d in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)
            out_net = model(x1_pad, x2_pad)
            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'])
            MSE_Loss.update(out_criterion['mse_loss'])
            BPP_Loss.update(out_criterion['bpp_loss'])

            if d2['modal'] == 'nir':
                x2 = torch.mean(x2, dim=1).unsqueeze(dim=1)
                out_net['x2_hat'] = torch.mean(out_net['x2_hat'], dim=1).unsqueeze(dim=1)
            else:
                x1 = torch.mean(x1, dim=1).unsqueeze(dim=1)
                out_net['x1_hat'] = torch.mean(out_net['x1_hat'], dim=1).unsqueeze(dim=1)

            metric1 = compute_metrics(x1, out_net['x1_hat'])
            metric2 = compute_metrics(x2, out_net['x2_hat'])
            PSNR1.update(metric1['psnr'])
            PSNR2.update(metric2['psnr'])
            MS_SSIM1.update(metric1['ms-ssim'])
            MS_SSIM2.update(metric2['ms-ssim'])

            loop.set_description(f"Epoch {epoch}")

    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
          f'\tLoss: {Loss.avg:.3f} |'
          f'\tBpp loss: {BPP_Loss.avg / 2:.4f} |'
          f'\tMSE loss: {MSE_Loss.avg:.5f} |'
          f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.3f} |'
          f'\tPSNR1 (dB): {PSNR1.avg:.3f} |'
          f'\tPSNR2 (dB): {PSNR2.avg:.3f} |'
          f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.3f} |'
          f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.3f} |'
          f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.3f} ')

    return Loss.avg
