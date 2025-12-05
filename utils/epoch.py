import os
import sys
import torch
import csv
from utils import *
from tqdm import tqdm
import torch.nn.functional as F
import numpy as np
from .tools import *
from compressai.utils.eval_model.__main__ import compute_metrics
import time
import pyiqa
import torch.distributed as dist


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

        Loss.update(out_criterion['loss'].item())
        AUX_Loss.update(aux_loss.item())
        MSE_Loss.update(out_criterion['mse_loss'].item())
        BPP_Loss.update(out_criterion['bpp_loss'].item())
        disp_dict = {
            'loss': f'{Loss.avg:.3f}',
            'bpp': f'{BPP_Loss.avg:.3f}',
            'mse': f'{MSE_Loss.avg:.4f}',
            'aux': f'{AUX_Loss.avg:.0f}',
        }
        loop.set_description(f"Epoch {epoch}")
        loop.set_postfix(disp_dict)
    return Loss.avg

def train_fsdp_epoch(epoch, dataloader, model, criterion, optimizer, aux_optimizer, rank, world_size, sampler=None):
    model.train()
    Loss = AverageMeter()
    
    AUX_Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120) if rank == 0 else enumerate(dataloader)
    if sampler:
        sampler.set_epoch(epoch)
    for i, d in loop:
        d1, d2 = d[0], d[1]
        x1 = d1['data'].to(rank)
        x2 = d2['data'].to(rank)
        optimizer.zero_grad()
        aux_optimizer.zero_grad()

        out_net = model(x1, x2)

        out_criterion = criterion(out_net, x1, x2)
        out_criterion['loss'].backward()
        optimizer.step()
        aux_loss = model.module.aux_loss()
        aux_loss.backward()
        aux_optimizer.step()

        Loss.update(out_criterion['loss'].item())
        AUX_Loss.update(aux_loss.item())
        MSE_Loss.update(out_criterion['mse_loss'].item())
        BPP_Loss.update(out_criterion['bpp_loss'].item())

        if rank == 0:
            disp_dict = {
                'loss': f'{Loss.avg:.3f}',
                'bpp': f'{BPP_Loss.avg:.3f}',
                'mse': f'{MSE_Loss.avg:.4f}',
                'aux': f'{AUX_Loss.avg:.0f}',
            }
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(disp_dict)

    Loss.reduce_tensor(rank)
    return Loss.avg
    

def test_epoch(epoch, dataloader, model, criterion, metric):
    device = next(model.parameters()).device
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    TIME = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)
    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'y3', 'z1', 'z2', 'z3']}

    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for i, d in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)

            torch.cuda.synchronize()
            starter.record()

            out_net = model(x1_pad, x2_pad)

            ender.record()
            torch.cuda.synchronize()
            codec_time = starter.elapsed_time(ender)
            TIME.update(codec_time)

            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k])

            iqa1 = compute_iqa(metric=iqa, org=x1, rec=out_net['x1_hat'])
            iqa2 = compute_iqa(metric=iqa, org=x2, rec=out_net['x2_hat'])

            if d1['modal'][0] == 'rgb':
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
            IQA1.update(iqa1)
            IQA2.update(iqa2)

            loop.set_description(f"Epoch {epoch}")

    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
          f'\tCodec Time:{TIME.avg :.3f} ms |'
          f'\nLoss: {Loss.avg:.3f} |'
          f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
          f'\tMSE loss: {MSE_Loss.avg:.5f} |'
          f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
          f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
          f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
          f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
          f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
          f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} '
          f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
          f'\t{iqa_name}1: {IQA1.avg:.4f} |'
          f'\t{iqa_name}2: {IQA2.avg:.4f}')
    
    print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
    for i, k in enumerate(bpp_dict.keys()):
        end = '\t' if i < len(bpp_dict) - 1 else '\n'
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end=end)

    return Loss.avg

def test_fsdp_epoch(epoch, dataloader, model, criterion, rank):
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120) if rank == 0 else enumerate(dataloader)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'y3', 'z1', 'z2', 'z3']}

    with torch.no_grad():
        for i, d in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(rank)
            x2 = d2['data'].to(rank)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)
            out_net = model(x1_pad, x2_pad)
            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            if d1['modal'][0] == 'rgb':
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

            if rank == 0:
                loop.set_description(f"Epoch {epoch}")

    Loss.reduce_tensor(rank)
    MSE_Loss.reduce_tensor(rank)
    BPP_Loss.reduce_tensor(rank)
    PSNR1.reduce_tensor(rank)
    PSNR2.reduce_tensor(rank)
    MS_SSIM1.reduce_tensor(rank)
    MS_SSIM2.reduce_tensor(rank)
    for k in bpp_dict.keys():
        bpp_dict[k].reduce_tensor(rank)
    if rank == 0:
        print(f'Test epoch {epoch}:'
            f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
            f'\tLoss: {Loss.avg:.3f} |'
            f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
            f'\tMSE loss: {MSE_Loss.avg:.5f} |'
            f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
            f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
            f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
            f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
            f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
            f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} ')
        
        print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
        for i, k in enumerate(bpp_dict.keys()):
            end = '\t' if i < len(bpp_dict) - 1 else '\n'
            print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end=end)

    return Loss.avg

def test_epoch_save(epoch, dataloader, model, criterion, logdir, metric, writer=None):
    device = next(model.parameters()).device
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'y3', 'z1', 'z2', 'z3']}

    if logdir:
        logdir.mkdir(parents=True, exist_ok=True)
        csv_file = open(logdir / 'result.csv', 'w')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["file_name", "bpp", "psnr", "psnr1", "psnr2", "ms-ssim", "ms-ssim1", "ms-ssim2"])

    if writer:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=logdir.__str__())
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
            save_picture(out_net['x1_hat'], d1['file'][0], logdir)
            save_picture(out_net['x2_hat'], d2['file'][0], logdir)
            out_criterion = criterion(out_net, x1, x2)

            save_picture(Pad.repadding(model.x1u), d1['file'][0], logdir, 'x1u', normalize=False) # 在模型forward中添加self.fc_3 = fc_3
            save_picture(Pad.repadding(model.x2u), d1['file'][0], logdir, 'x2u', normalize=False)
            save_picture(Pad.repadding(model.x1c), d1['file'][0], logdir, 'x1c', normalize=True)
            save_picture(Pad.repadding(model.x2c), d1['file'][0], logdir, 'x2c', normalize=True)

            save_picture(Pad.repadding(model.x1u_h), d1['file'][0], logdir, 'x1u_h', normalize=False) # 在模型forward中添加self.fc_3 = fc_3
            save_picture(Pad.repadding(model.x2u_h), d1['file'][0], logdir, 'x2u_h', normalize=False)
            save_picture(Pad.repadding(model.x1c_h), d1['file'][0], logdir, 'x1c_h', normalize=True)
            save_picture(Pad.repadding(model.x2c_h), d1['file'][0], logdir, 'x2c_h', normalize=True)

            Loss.update(out_criterion['loss'])
            MSE_Loss.update(out_criterion['mse_loss'])
            BPP_Loss.update(out_criterion['bpp_loss'])

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k])

            iqa1 = compute_iqa(metric=iqa, org=x1, rec=out_net['x1_hat'])
            iqa2 = compute_iqa(metric=iqa, org=x2, rec=out_net['x2_hat'])

            if d1['modal'][0] == 'rgb':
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
            IQA1.update(iqa1)
            IQA2.update(iqa2)

            loop.set_description(f"Epoch {epoch}")

            if logdir:
                name = Path(d1['file'][0]).name
                csv_writer.writerow([name, out_criterion['bpp_loss'].item() / 2, (metric1['psnr']+metric2['psnr'])/2, metric1['psnr'], metric2['psnr'], (metric1['ms-ssim']+metric2['ms-ssim'])/2, metric1['ms-ssim'], metric2['ms-ssim']])


    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
          f'\tLoss: {Loss.avg:.3f} |'
          f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
          f'\tMSE loss: {MSE_Loss.avg:.5f} |'
          f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
          f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
          f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
          f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
          f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
          f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} |'
          f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
          f'\t{iqa_name}1: {IQA1.avg:.4f} |'
          f'\t{iqa_name}2: {IQA2.avg:.4f}')
    
    print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
    for k in bpp_dict.keys():
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end='\t')
    print('\n')

    if logdir:
        csv_writer.writerow(['average', BPP_Loss.avg.item() / 2, (PSNR1.avg + PSNR2.avg) / 2, PSNR1.avg, PSNR2.avg, (MS_SSIM1.avg + MS_SSIM2.avg) / 2, MS_SSIM1.avg, MS_SSIM2.avg])
        csv_file.close()

    return Loss.avg



def test_epoch_ag(epoch, dataloader, model, criterion, logdir, writer=None):
    device = next(model.parameters()).device
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    iqa = pyiqa.create_metric("vif", device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)

    bpp_dict = {y: AverageMeter() for y in ['y1u', 'y2u', 'y1c', 'y2c']}

    if logdir:
        logdir.mkdir(parents=True, exist_ok=True)
        csv_file = open(logdir / 'result.csv', 'w')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["file_name", "bpp", "psnr", "psnr1", "psnr2", "ms-ssim", "ms-ssim1", "ms-ssim2"])

    if writer:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=logdir.__str__())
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
            save_picture(out_net['x1_hat'], d1['file'][0], logdir)
            save_picture(out_net['x2_hat'], d2['file'][0], logdir)
            out_criterion = criterion(out_net, x1, x2)

            # save_picture(Pad.repadding(model.x1u), d1['file'][0], logdir, 'x1u', normalize=False) # 在模型forward中添加self.fc_3 = fc_3
            # save_picture(Pad.repadding(model.x2u), d1['file'][0], logdir, 'x2u', normalize=False)
            # save_picture(Pad.repadding(model.x1c), d1['file'][0], logdir, 'x1c', normalize=False)
            # save_picture(Pad.repadding(model.x2c), d1['file'][0], logdir, 'x2c', normalize=False)

            Loss.update(out_criterion['loss'])
            MSE_Loss.update(out_criterion['mse_loss'])
            BPP_Loss.update(out_criterion['bpp_loss'])

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k])

            if d1['modal'][0] == 'rgb':
                x2 = torch.mean(x2, dim=1).unsqueeze(dim=1)
                out_net['x2_hat'] = torch.mean(out_net['x2_hat'], dim=1).unsqueeze(dim=1)
            else:
                x1 = torch.mean(x1, dim=1).unsqueeze(dim=1)
                out_net['x1_hat'] = torch.mean(out_net['x1_hat'], dim=1).unsqueeze(dim=1)

            metric1 = compute_metrics(x1, out_net['x1_hat'])
            iqa1 = compute_iqa(metric=iqa, org=x1, rec=out_net['x1_hat'])
            metric2 = compute_metrics(x2, out_net['x2_hat'])
            iqa2 = compute_iqa(metric=iqa, org=x2, rec=out_net['x2_hat'])
            PSNR1.update(metric1['psnr'])
            PSNR2.update(metric2['psnr'])
            MS_SSIM1.update(metric1['ms-ssim'])
            MS_SSIM2.update(metric2['ms-ssim'])
            IQA1.update(iqa1)
            IQA2.update(iqa2)

            loop.set_description(f"Epoch {epoch}")

            if logdir:
                name = Path(d1['file'][0]).name
                csv_writer.writerow([name, out_criterion['bpp_loss'].item() / 2, (metric1['psnr']+metric2['psnr'])/2, metric1['psnr'], metric2['psnr'], (metric1['ms-ssim']+metric2['ms-ssim'])/2, metric1['ms-ssim'], metric2['ms-ssim']])


    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
          f'\tLoss: {Loss.avg:.3f} |'
          f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
          f'\tMSE loss: {MSE_Loss.avg:.5f} |'
          f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
          f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
          f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
          f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
          f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
          f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} |'
          f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f} |'
          f'\t{iqa_name}1: {IQA1.avg:.4f} |'
          f'\t{iqa_name}2: {IQA2.avg:.4f}')
    
    print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
    for k in bpp_dict.keys():
        print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end='\t')
    print('\n')

    if logdir:
        csv_writer.writerow(['average', BPP_Loss.avg.item() / 2, (PSNR1.avg + PSNR2.avg) / 2, PSNR1.avg, PSNR2.avg, (MS_SSIM1.avg + MS_SSIM2.avg) / 2, MS_SSIM1.avg, MS_SSIM2.avg])
        csv_file.close()

    return Loss.avg

def inference_epoch(epoch, dataloader, model, metric):
    device = next(model.parameters()).device
    model.eval()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    IQA1 = AverageMeter()
    IQA2 = AverageMeter()
    TIME_ENC = AverageMeter()
    TIME_DEC = AverageMeter()
    iqa = pyiqa.create_metric(metric, device=device)
    iqa_name = iqa.metric_name
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=100)
    starter, encoder, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    with torch.no_grad():
        for i, d in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(device)
            x2 = d2['data'].to(device)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)

            torch.cuda.synchronize()
            starter.record()

            out_enc = model.compress(x1_pad, x2_pad)

            encoder.record()
            torch.cuda.synchronize()
            TIME_ENC.update(starter.elapsed_time(encoder))

            out_dec = model.decompress(out_enc['strings'], out_enc['shape'])

            ender.record()
            torch.cuda.synchronize()
            TIME_DEC.update(encoder.elapsed_time(ender))

            out_dec['x1_hat'], out_dec['x2_hat'] = Pad.repadding(out_dec['x1_hat']), Pad.repadding(out_dec['x2_hat'])

            num_pixels = x1.shape[0] * x1.shape[2] * x1.shape[3]
            bpp = sum(len(s[0]) for s in out_enc["strings"]) * 8.0 / num_pixels
            BPP_Loss.update(bpp)

            if d1['modal'][0] == 'rgb':
                x2 = torch.mean(x2, dim=1).unsqueeze(dim=1)
                out_dec['x2_hat'] = torch.mean(out_dec['x2_hat'], dim=1).unsqueeze(dim=1)
            else:
                x1 = torch.mean(x1, dim=1).unsqueeze(dim=1)
                out_dec['x1_hat'] = torch.mean(out_dec['x1_hat'], dim=1).unsqueeze(dim=1)

            metric1 = compute_metrics(x1, out_dec['x1_hat'])
            iqa1 = compute_iqa(metric=iqa, org=x1, rec=out_dec['x1_hat'])
            metric2 = compute_metrics(x2, out_dec['x2_hat'])
            iqa2 = compute_iqa(metric=iqa, org=x2, rec=out_dec['x2_hat'])
            PSNR1.update(metric1['psnr'])
            PSNR2.update(metric2['psnr'])
            MS_SSIM1.update(metric1['ms-ssim'])
            MS_SSIM2.update(metric2['ms-ssim'])
            IQA1.update(iqa1)
            IQA2.update(iqa2)

            loop.set_description(f"Epoch {epoch}")

    print(f'Test epoch {epoch}:'
          f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")}'
          f'\nEncoder Time:{TIME_ENC.avg :.3f} ms |'
          f'\tDecoder Time:{TIME_DEC.avg :.3f} ms |'
          f'\tCodec Time:{(TIME_ENC.avg + TIME_DEC.avg) :.3f} ms |'
          f'\tBpp: {BPP_Loss.avg / 2:.5f}'
          f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f}'
          f'\tPSNR1 (dB): {PSNR1.avg:.4f}'
          f'\tPSNR2 (dB): {PSNR2.avg:.4f}'
          f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f}'
          f'\tMS-SSIM1: {MS_SSIM1.avg:.4f}'
          f'\tMS-SSIM2: {MS_SSIM2.avg:.4f}'
          f'\n{iqa_name}: {(IQA1.avg + IQA2.avg) / 2:.4f}'
          f'\t{iqa_name}1: {IQA1.avg:.4f}'
          f'\t{iqa_name}2: {IQA2.avg:.4f}')
    
    print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")

def test_fsdp_cheng(epoch, dataloader, model, criterion, rank):
    model.eval()
    Loss = AverageMeter()
    MSE_Loss = AverageMeter()
    BPP_Loss = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120) if rank == 0 else enumerate(dataloader)

    bpp_dict = {y: AverageMeter() for y in ['y1u', 'y2u', 'y1c', 'y2c']}

    with torch.no_grad():
        for i, d in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(rank)
            x2 = d2['data'].to(rank)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)
            out_net = model(x1_pad, x2_pad)
            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            out_criterion = criterion(out_net, x1, x2)

            Loss.update(out_criterion['loss'].item())
            MSE_Loss.update(out_criterion['mse_loss'].item())
            BPP_Loss.update(out_criterion['bpp_loss'].item())

            bpps = criterion.compute_bpp(out_net)
            for k in bpps.keys():
                bpp_dict[k].update(bpps[k].item())

            if d1['modal'][0] == 'rgb':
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

            if rank == 0:
                loop.set_description(f"Epoch {epoch}")

    Loss.reduce_tensor(rank)
    MSE_Loss.reduce_tensor(rank)
    BPP_Loss.reduce_tensor(rank)
    PSNR1.reduce_tensor(rank)
    PSNR2.reduce_tensor(rank)
    MS_SSIM1.reduce_tensor(rank)
    MS_SSIM2.reduce_tensor(rank)
    for k in bpp_dict.keys():
        bpp_dict[k].reduce_tensor(rank)
    if rank == 0:
        print(f'Test epoch {epoch}:'
            f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
            f'\tLoss: {Loss.avg:.3f} |'
            f'\tBpp loss: {BPP_Loss.avg / 2:.5f} |'
            f'\tMSE loss: {MSE_Loss.avg:.5f} |'
            f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
            f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
            f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
            f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
            f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
            f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} ')
        
        print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
        for i, k in enumerate(bpp_dict.keys()):
            end = '\t' if i < len(bpp_dict) - 1 else '\n'
            print(f'{k} bpp: {bpp_dict[k].avg:.4f}', end=end)

    return Loss.avg
