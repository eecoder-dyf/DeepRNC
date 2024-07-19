import os
import sys
import torch
import argparse
import time
import compressai
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.tools import *
from datasets.image_enchance import ImageFolder_EN
from model.restormer import RestoreNet, CrossRestormer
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

def setup(rank, world_size, port=12345):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

def train_fsdp_epoch(epoch, dataloader, model, criterion, optimizer, rank, world_size, sampler=None):
    model.train()
    Loss = AverageMeter()

    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120) if rank == 0 else enumerate(dataloader)
    if sampler:
        sampler.set_epoch(epoch)
    for i, (d, gt) in loop:
        d1, d2 = d[0], d[1]
        x1 = d1['data'].to(rank)
        x2 = d2['data'].to(rank)
        x1_gt = gt[0]['data'].to(rank)
        x2_gt = gt[1]['data'].to(rank)
        optimizer.zero_grad()

        out_net = model(x1, x2)
        x1_hat, x2_hat = out_net['x1_hat'], out_net['x2_hat']

        loss1 = criterion(x1_hat, x1_gt)
        loss2 = criterion(x2_hat, x2_gt)
        loss = loss1 + loss2
        loss.backward()
        optimizer.step()

        Loss.update(loss.item())

        if rank == 0:
            disp_dict = {
                'loss': f'{Loss.avg*(255**2):.3f}',
            }
            loop.set_description(f"Epoch {epoch}")
            loop.set_postfix(disp_dict)

    Loss.reduce_tensor(rank)
    return Loss.avg

def test_fsdp_epoch(epoch, dataloader, model, criterion, rank, logdir=None):
    model.eval()
    Loss = AverageMeter()
    PSNR1_ini = AverageMeter()
    PSNR2_ini = AverageMeter()
    PSNR1 = AverageMeter()
    PSNR2 = AverageMeter()
    MS_SSIM1_ini = AverageMeter()
    MS_SSIM2_ini = AverageMeter()
    MS_SSIM1 = AverageMeter()
    MS_SSIM2 = AverageMeter()
    loop = tqdm(enumerate(dataloader), total=len(dataloader), ncols=120) if rank == 0 else enumerate(dataloader)

    bpp_dict = {y: AverageMeter() for y in ['y1', 'y2', 'y3', 'z1', 'z2', 'z3']}

    with torch.no_grad():
        for i, (d, gt) in loop:
            d1, d2 = d[0], d[1]
            x1 = d1['data'].to(rank)
            x2 = d2['data'].to(rank)
            x1_gt = gt[0]['data'].to(rank)
            x2_gt = gt[1]['data'].to(rank)
            
            h, w = x1.shape[2], x1.shape[3]
            Pad = TestPadding(h=h, w=w, p=64)
            x1_pad, x2_pad = Pad.padding(x1), Pad.padding(x2)
            out_net = model(x1_pad, x2_pad)
            out_net['x1_hat'], out_net['x2_hat'] = Pad.repadding(out_net['x1_hat']), Pad.repadding(out_net['x2_hat'])

            loss1 = criterion(out_net['x1_hat'], x1_gt)
            loss2 = criterion(out_net['x2_hat'], x2_gt)
            loss = loss1 + loss2

            Loss.update(loss.item())

            if d1['modal'][0] == 'rgb':
                x2 = torch.mean(x2, dim=1).unsqueeze(dim=1)
                x2_gt = torch.mean(x2_gt, dim=1).unsqueeze(dim=1)
                out_net['x2_hat'] = torch.mean(out_net['x2_hat'], dim=1).unsqueeze(dim=1)
            else:
                x1 =  torch.mean(x1, dim=1).unsqueeze(dim=1)
                x1_gt = torch.mean(x1_gt, dim=1).unsqueeze(dim=1)
                out_net['x1_hat'] = torch.mean(out_net['x1_hat'], dim=1).unsqueeze(dim=1)

            if logdir:
                save_picture(out_net['x1_hat'], d1['file'][0], logdir)
                save_picture(out_net['x2_hat'], d2['file'][0], logdir)

            metric1 = compute_metrics(x1_gt, out_net['x1_hat'])
            metric2 = compute_metrics(x2_gt, out_net['x2_hat'])
            metric1_ini = compute_metrics(x1_gt, x1)
            metric2_ini = compute_metrics(x2_gt, x2)
            PSNR1.update(metric1['psnr'])
            PSNR2.update(metric2['psnr'])
            MS_SSIM1.update(metric1['ms-ssim'])
            MS_SSIM2.update(metric2['ms-ssim'])
            PSNR1_ini.update(metric1_ini['psnr'])
            PSNR2_ini.update(metric2_ini['psnr'])
            MS_SSIM1_ini.update(metric1_ini['ms-ssim'])
            MS_SSIM2_ini.update(metric2_ini['ms-ssim'])

            if rank == 0:
                loop.set_description(f"Epoch {epoch}")

    Loss.reduce_tensor(rank)
    PSNR1.reduce_tensor(rank)
    PSNR2.reduce_tensor(rank)
    MS_SSIM1.reduce_tensor(rank)
    MS_SSIM2.reduce_tensor(rank)
    PSNR1_ini.reduce_tensor(rank)
    PSNR2_ini.reduce_tensor(rank)
    MS_SSIM1_ini.reduce_tensor(rank)
    MS_SSIM2_ini.reduce_tensor(rank)
    for k in bpp_dict.keys():
        bpp_dict[k].reduce_tensor(rank)
    if rank == 0:
        print(f'Test epoch {epoch}:'
            f'Time: {time.strftime("%Y-%m-%d %H:%M:%S")} |'
            f'\tLoss: {Loss.avg*(255**2):.3f} |'
            f'\nPSNR (dB): {(PSNR1.avg + PSNR2.avg) / 2:.4f} |'
            f'\tPSNR1 (dB): {PSNR1.avg:.4f} |'
            f'\tPSNR2 (dB): {PSNR2.avg:.4f} |'
            f'\nMS-SSIM: {(MS_SSIM1.avg + MS_SSIM2.avg) / 2:.4f} |'
            f'\tMS-SSIM1 (dB): {MS_SSIM1.avg:.4f} |'
            f'\tMS-SSIM2 (dB): {MS_SSIM2.avg:.4f} |'
            f'\nPSNR_ini (dB): {(PSNR1_ini.avg + PSNR2_ini.avg) / 2:.4f} |'
            f'\tPSNR1_ini (dB): {PSNR1_ini.avg:.4f} |'
            f'\tPSNR2_ini (dB): {PSNR2_ini.avg:.4f} |'
            f'\nMS_SSIM_ini (dB): {(MS_SSIM1_ini.avg + MS_SSIM2_ini.avg) / 2:.4f} |'
            f'\tMS_SSIM1_ini (dB): {MS_SSIM1_ini.avg:.4f} |'
            f'\tMS_SSIM2_ini (dB): {MS_SSIM2_ini.avg:.4f} |')
        
        print(f"modal1: {d1['modal']}, modal2: {d2['modal']}")
    return Loss.avg


def parse_args(argv):
    parser = argparse.ArgumentParser(
        add_help=False,
    )

    # Common options.
    parser.add_argument(
        "--dataset", 
        type=str,
        default="/home/dyf/database/RGB-NIR",
        help="dataset path")
    
    parser.add_argument(
        "--dataset-gt", 
        type=str,
        default="/home/dyf/database/RGB-NIR",
        help="dataset path")
    
    parser.add_argument(
        '--lambda',
        dest='lmbda',
        type=float,
        default=1e-2,
        help='Bit-rate distortion parameter (default: %(default)s)'
    )

    parser.add_argument(
        "--cuda",
        action="store_true",
        help="enable CUDA",
    )

    parser.add_argument(
        "-n",
        "--num-workers",
        type=int,
        default=4,
        help="Dataloaders threads (default: %(default)s)",
    )

    parser.add_argument(
        "-e",
        "--epochs",
        default=1000,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )

    parser.add_argument(
        "--warmup-epochs",
        default=0,
        type=int,
        help="Number of warmup epochs (default: %(default)s)",
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=2,
        default=(256, 256),
        help="Size of the patches to be cropped (default: %(default)s)",
    )

    parser.add_argument(
        '-b',
        '--batch-size',
        type=int,
        default=4,
        help='batch size'
    )

    parser.add_argument(
        "-lr",
        "--learning-rate",
        default=1e-4,
        type=float,
        help="Learning rate (default: %(default)s)",
    )

    parser.add_argument(
        "--seed", type=float, help="Set random seed for reproducibility"
    )

    parser.add_argument(
        '--exp-name',
        type=str,
        default='experiment',
        help='Experiment name, decide the folder of experiment'
    )

    parser.add_argument(
        '--load-checkpoint',
        type=str,
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--pretrained',
        type=str,
        help='Load pretrained checkpoint name'
    )

    parser.add_argument(
        '--save-checkpoint',
        type=str,
        default='enhance_best_loss.pth.tar',
        help='Load checkpoint name'
    )

    parser.add_argument(
        '--save',
        action='store_true',
        help='Save model to disk'
    )

    parser.add_argument(
        '--eval',
        action='store_true',
        help='Only evaluate the model'
    )

    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Visualize result'
    )

    parser.add_argument(
        '--no-optim',
        action='store_true',
        help='whether to load optimizer'
    )

    args = parser.parse_args(argv)
    return args



def main(rank, world_size, args, port):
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

    if args.eval:
        test_dataset = ImageFolder_EN(root=args.dataset, root_gt=args.dataset_gt, split='test', channels=3, modal_list=['rgb', 'nir'])
        test_loader = DataLoader(test_dataset, batch_size=1, num_workers=args.num_workers, pin_memory=True)
        net = RestoreNet(inp_channels=3, out_channels=3).to(rank)
        checkpoint = torch.load(args.load_checkpoint)
        net.load_state_dict(checkpoint["state_dict"])
        net = DDP(net, find_unused_parameters=True)
        logdir = Path(args.load_checkpoint).parent / "enh_vis" if args.visualize else None
        test_fsdp_epoch(0, test_loader, net, nn.MSELoss(), rank, logdir=logdir)
        cleanup()
        return

    train_dataset = ImageFolder_EN(root=args.dataset, root_gt=args.dataset_gt, split='train', size=args.patch_size, channels=3,
                                   modal_list=['rgb', 'nir'])
    val_dataset = ImageFolder_EN(root=args.dataset, root_gt=args.dataset_gt, split='val', size=args.patch_size, channels=3,
                                 modal_list=['rgb', 'nir'])
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)


    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, sampler=val_sampler, batch_size=1, num_workers=args.num_workers, pin_memory=True)

    
    # my_auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1000)
    torch.cuda.set_device(rank)
    init_start_event = torch.cuda.Event(enable_timing=True)
    init_end_event = torch.cuda.Event(enable_timing=True)

    net = RestoreNet(inp_channels=3, out_channels=3).to(rank)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.learning_rate)
    reduce_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.7, patience=20, verbose=True)
    if args.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / args.warmup_epochs), last_epoch=-1)
    criterion = nn.MSELoss()
    save_checkpoint_name = os.path.join(args.exp_name, f'lambda_{args.lmbda}', args.save_checkpoint)
    checkpoint = args.load_checkpoint if args.load_checkpoint else save_checkpoint_name

    last_epoch = -1
    if rank == 0:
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
    net = DDP(net)

    if args.save:
        writer = SummaryWriter(os.path.join(args.exp_name, f'lambda_{args.lmbda}', 'tblog'))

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
    args = parse_args(sys.argv[1:])
    mp.spawn(main, args=(WORLD_SIZE, args, port), nprocs=WORLD_SIZE, join=True)
