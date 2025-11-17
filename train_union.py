import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.tools import *
from utils.epoch import train_fsdp_epoch, test_fsdp_epoch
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

def setup(rank, world_size, port=12335):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)

    # initialize the process group
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    dist.destroy_process_group()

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
    val_dataset = ImageFolder_MM(root=args.dataset, split='val', size=args.test_patch_size, channels=3,
                                 modal_list=['rgb', 'nir'])
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)


    train_loader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, sampler=val_sampler, batch_size=1, num_workers=args.num_workers, pin_memory=True)

    
    # my_auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1000)
    torch.cuda.set_device(rank)
    init_start_event = torch.cuda.Event(enable_timing=True)
    init_end_event = torch.cuda.Event(enable_timing=True)

    net = MMCompressionWithEnhance(f_channels=64, N=args.N).to(rank)
    optimizer, aux_optimizer = configure_optimizers(net, args)

    # for params in net.parameters():
    #     params.requires_grad = False
    # for params in net.Compression.g_a_2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.g_s_2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.h_a_2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.h_s_2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.aft_conv2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.context_prediction2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.param_prediction2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.entropy_bottleneck2.parameters():
    #     params.requires_grad = True
    # for params in net.Compression.agnet.parameters():
    #     params.requires_grad = False
    # for params in net.Compression.aft_igdn2.parameters():
    #     params.requires_grad = True
    # for params in net.Enhancement.parameters():
    #     params.requires_grad = False
    # for params in net.Compression.agnet.parameters():
    #     params.requires_grad = False
    # for params in net.Compression.parameters():
    #     params.requires_grad = True
    # optimizer.param_groups.clear()
    # optimizer.add_param_group({'params': filter(lambda p: p.requires_grad, net.parameters())})


    reduce_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=args.patience, verbose=True)
    if args.warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: min(1.0, (epoch + 1) / args.warmup_epochs), last_epoch=-1)
    criterion = RateDistortionLoss_MM(lmbda=args.lmbda)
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
                    aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
                    aux_optimizer.param_groups[0]['lr'] = args.aux_learning_rate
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
                not_loaded_keys = [key for key in net.state_dict().keys() if key not in pretrained_dict_keys]
                print("load checkpoint partially ok, not load keys:", not_loaded_keys)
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
        writer = SummaryWriter(log_dir=save_checkpoint_name.replace('_best_loss.pth.tar', '.log'))

    init_start_event.record()

    best_loss = float("inf")
    val_loss = test_fsdp_epoch(last_epoch, val_loader, net, criterion, rank)
    best_loss = min(val_loss, best_loss)

    for epoch in range(last_epoch + 1, args.epochs + 1 + last_epoch):
        lr_scheduler = warmup_scheduler if (epoch-last_epoch+1) <= args.warmup_epochs else reduce_scheduler
        if rank == 0: print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_loss = train_fsdp_epoch(epoch, train_loader, net, criterion, optimizer, aux_optimizer, rank, world_size, train_sampler)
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
                        "aux_optimizer": aux_optimizer.state_dict(),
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
    args2, unknown = parser2.parse_known_args()
    args = parse_args(unknown)
    mp.spawn(main, args=(WORLD_SIZE, args, args2, port), nprocs=WORLD_SIZE, join=True)
