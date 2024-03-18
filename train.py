import os
import sys
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from utils.tools import *
from utils.epoch import test_epoch, train_epoch
from utils.config import parse_args
from datasets.image_mm import ImageFolder_MM
from model.net import MMComressionModel
import random
from collections import OrderedDict

def main(argv):
    args = parse_args(argv)
    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
    if args.save:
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
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=True,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, num_workers=args.num_workers, shuffle=True, pin_memory=True)

    net = MMComressionModel(f_channels=3, N=192)
    if args.cuda and torch.cuda.is_available():
        device = 'cuda'
        device_ids = list(range(torch.cuda.device_count()))
        torch.cuda.set_device('cuda:{}'.format(device_ids[0]))
        net = CustomDataParallel(net, device_ids)
        net = net.cuda(device=device_ids[0])
    else:
        device = 'cpu'

    optimizer, aux_optimizer = configure_optimizers(net, args)
    for params in net.agnet.parameters():
        params.requires_grad = False
    optimizer.param_groups.clear()
    optimizer.add_param_group({'params': filter(lambda p: p.requires_grad, net.parameters())})
    # lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")
    criterion = RateDistortionLoss_MM(lmbda=args.lmbda)
    save_checkpoint_name = os.path.join(args.exp_name, f'lambda_{args.lmbda}', args.save_checkpoint)
    checkpoint = args.load_checkpoint if args.load_checkpoint else save_checkpoint_name

    if args.agnet:
        agnet_ckpt = torch.load(args.agnet, map_location=device)
        agnet_statedict = OrderedDict()
        for key in agnet_ckpt['model']:
            if key.startswith("module."):
                k = key.replace("module.", "")
                agnet_statedict[k] = agnet_ckpt['model'][key]
        net.agnet.load_state_dict(agnet_statedict)
        print("load agnet ok")

    if os.path.exists(checkpoint):
        print("Loading", checkpoint)
        checkpoint = torch.load(checkpoint, map_location=device)
        checkpoint["state_dict"] = remove_module_dict(checkpoint["state_dict"])
        try:
            net.module.load_state_dict(checkpoint["state_dict"])
            if not args.no_optim:
                optimizer.load_state_dict(checkpoint["optimizer"])
                optimizer.param_groups[0]['lr'] = args.learning_rate
                aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
                aux_optimizer.param_groups[0]['lr'] = args.aux_learning_rate
                # lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            print("load full checkpoint ok")
            last_epoch = checkpoint["epoch"]
        except RuntimeError as e:
            # print(f'[Warning] Ignoring {e}')
            print("load full checkpoint failed, try to load partially")
            net, pretrained_dict = load_checkpoint_partially(net, checkpoint["state_dict"])
            pretrained_dict_keys = list(pretrained_dict.keys())
            print("load checkpoint partially ok, load keys:", pretrained_dict_keys)
            last_epoch = -1
    elif args.pretrained:
        net = load_pretrained_ckpt(net, args.pretrained)
        print("Loading pretrained ok", args.pretrained)
        last_epoch = -1
    else:
        print("train from none")
        last_epoch = -1


    if args.save:
        writer = SummaryWriter(os.path.join(args.exp_name, f'lambda_{args.lmbda}', 'tblog'))

    best_loss = float("inf")
    val_loss = test_epoch(last_epoch, val_loader, net, criterion)
    best_loss = min(val_loss, best_loss)

    for epoch in range(last_epoch + 1, args.epochs + 1 + last_epoch):
        print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_loss = train_epoch(epoch, train_loader, net, criterion, optimizer, aux_optimizer)
        val_loss = test_epoch(epoch, val_loader, net, criterion)
        # lr_scheduler.step(val_loss)
        if args.save:
            writer.add_scalar('train_loss', train_loss, global_step=epoch, walltime=None)
            writer.add_scalar('val_loss', val_loss, global_step=epoch, walltime=None)
        is_best = val_loss < best_loss
        best_loss = min(val_loss, best_loss)
        print(f'is_best: {is_best:}')
        if args.save:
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
        print('\n')


if __name__ == "__main__":
    main(sys.argv[1:])
