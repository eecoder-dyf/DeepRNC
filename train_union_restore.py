import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.tools import *
# from utils.epoch import train_fsdp_epoch, test_fsdp_epoch
from utils.config import parse_args
from datasets.image_mm import ImageFolder_MM
from model.net import MMCompressionWithEnhance
import random
from collections import OrderedDict
import functools
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    CPUOffload,
    BackwardPrefetch,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    enable_wrap,
    wrap,
)
import torch.distributed as dist
from tqdm import tqdm
from compressai.utils.eval_model.__main__ import compute_metrics
import time

def setup(rank, world_size, port=12335):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train_fsdp_epoch(epoch, dataloader, model, criterion, optimizer, rank, world_size, sampler=None):
    model.train()
    Loss = AverageMeter()
    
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

        out_net = model(x1, x2)

        out_criterion = criterion(out_net, x1, x2)
        out_criterion.backward()
        optimizer.step()

        Loss.update(out_criterion.item())

        if rank == 0:
            disp_dict = {
                'loss': f'{Loss.avg:.3f}',
            }
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(disp_dict)

    Loss.reduce_tensor(rank)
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

            bpps = criterion.compute_bpp(out_net)
            total_bpp = sum(bpps.values())
            loss = out_criterion + total_bpp

            Loss.update(loss.item())
            MSE_Loss.update(out_criterion.item())
            BPP_Loss.update(total_bpp.item())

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

def main(rank, world_size, args, args2, port):
    setup(rank, world_size, port)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    if args.save:
        if rank == 0:
            os.makedirs(args.exp_name, exist_ok=True)
            try:
                backup_git_repository('.', args.exp_name)
                print("backup git repository ok")
            except Exception as e:
                print("No git repository found. Try to backup model folder.")
                os.system(f"cp -r ./model {args.exp_name}")

    train_dataset = ImageFolder_MM(root=args.dataset, split='train', size=args.patch_size, channels=3,
                                   modal_list=['rgb', 'nir'])
    val_dataset = ImageFolder_MM(root=args.dataset, split='val', size=args.patch_size, channels=3,
                                 modal_list=['rgb', 'nir'])
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)


    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_dataset, sampler=val_sampler, batch_size=1, num_workers=args.num_workers, pin_memory=False)

    
    # my_auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1000)
    torch.cuda.set_device(rank)
    init_start_event = torch.cuda.Event(enable_timing=True)
    init_end_event = torch.cuda.Event(enable_timing=True)

    net = MMCompressionWithEnhance(f_channels=3, N=128).to(rank)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)

    for params in net.Compression.parameters():
        params.requires_grad = False

    optimizer.param_groups.clear()
    optimizer.add_param_group({'params': filter(lambda p: p.requires_grad, net.parameters())})


    reduce_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.7, patience=20, verbose=True)
    if args.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / args.warmup_epochs), last_epoch=-1)
    criterion = RateDistortionLoss_MM(lmbda=args.lmbda, no_bpp=True)
    save_checkpoint_name = os.path.join(args.exp_name, f'lambda_{args.lmbda}', args.save_checkpoint)
    checkpoint = args.load_checkpoint if args.load_checkpoint else save_checkpoint_name

    last_epoch = -1
    if rank == 0:
        if args2.enhancenet:
            enhance_ckpt = torch.load(args2.enhancenet, map_location='cpu')
            enhance_statedict = remove_module_dict(state_dict=enhance_ckpt['state_dict'])
            net.Enhancement.load_state_dict(enhance_statedict)
            print("load enhancenet ok")

        if args2.compression:
            compression_ckpt = torch.load(args2.compression, map_location='cpu')
            compression_statedict = remove_module_dict(state_dict=compression_ckpt['state_dict'])
            net.Compression.load_state_dict(compression_statedict)
            print("load compression ok")
            
        if os.path.exists(checkpoint):
            print("Loading", checkpoint)
            checkpoint = torch.load(checkpoint, map_location='cpu')
            checkpoint["state_dict"] = remove_module_dict(checkpoint["state_dict"])
            try:
                net.load_state_dict(checkpoint["state_dict"])
                if not args.no_optim:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                    optimizer.param_groups[0]['lr'] = args.learning_rate
                    print("load optimizer ok")
                    # lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
                print("load full checkpoint ok")
                last_epoch = checkpoint["epoch"]
            except RuntimeError as e:
                # print(f'[Warning] Ignoring {e}')
                print("load full checkpoint failed, try to load partially")
                net, pretrained_dict = load_checkpoint_partially(net, checkpoint["state_dict"])
                pretrained_dict_keys = list(pretrained_dict.keys())
                del pretrained_dict
                print("load checkpoint partially ok, load keys:", pretrained_dict_keys)
        elif args.pretrained:
            net = load_pretrained_ckpt(net, args.pretrained)
            print("Loading pretrained ok", args.pretrained)
        else:
            print("train from none")

    last_epoch = torch.tensor(last_epoch, dtype=torch.int32, device=rank)
    dist.all_reduce(last_epoch, op=dist.ReduceOp.MAX)
    last_epoch = last_epoch.item()
    

    # net = FSDP(net, auto_wrap_policy=my_auto_wrap_policy)
    net = DDP(net, find_unused_parameters=True)

    if args.save:
        logname = save_checkpoint_name.replace('_best_loss.tar.pth', '.log')
        writer = SummaryWriter(os.path.join(args.exp_name, f'lambda_{args.lmbda}', logname))

    init_start_event.record()

    best_loss = float("inf")
    val_loss = test_fsdp_epoch(last_epoch, val_loader, net, criterion, rank)
    best_loss = min(val_loss, best_loss)

    for epoch in range(last_epoch + 1, args.epochs + 1 + last_epoch):
        lr_scheduler = warmup_scheduler if (epoch-last_epoch+1) <= args.warmup_epochs else reduce_scheduler
        if rank == 0: print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_loss = train_fsdp_epoch(epoch, train_loader, net, criterion, optimizer, rank, world_size, train_sampler)
        val_loss = test_fsdp_epoch(epoch, val_loader, net, criterion, rank)
        lr_scheduler.step(val_loss) if isinstance(lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else lr_scheduler.step()
        if args.save and rank == 0:
            writer.add_scalar('train_loss', train_loss, global_step=epoch, walltime=None)
            writer.add_scalar('val_loss', val_loss, global_step=epoch, walltime=None)
        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)
        if rank == 0: print(f'is_best: {is_best:}')
        if args.save:
            dist.barrier()
            if rank == 0:
                print("saveing checkpoint to ", save_checkpoint_name)
                save_checkpoint(
                    {
                        'epoch': epoch,
                        'state_dict': net.module.state_dict(),
                        'loss': val_loss,
                        'optimizer': optimizer.state_dict(),
                        # "lr_scheduler": lr_scheduler.state_dict(),
                    }, is_best, filename=save_checkpoint_name)  # 改成了True,每个都保存，注意改回来
        if rank == 0: print('\n')

    init_end_event.record()
    cleanup()

if __name__ == "__main__":
    WORLD_SIZE = torch.cuda.device_count()
    port = random.randint(10000, 20000)
    import argparse
    parser2 = argparse.ArgumentParser(add_help=False)
    parser2.add_argument('--enhancenet', type=str, help='load enhancement model')
    parser2.add_argument('--compression', type=str, help='load compression model')
    parser2.add_argument('--only-distortion', type=str, help='only distorion loss')
    args2, unknown = parser2.parse_known_args()
    args = parse_args(unknown)
    mp.spawn(main, args=(WORLD_SIZE, args, args2, port), nprocs=WORLD_SIZE, join=True)
