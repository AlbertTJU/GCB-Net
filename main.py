import os
import random
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model import GCBNet
from loss import Loss
from dataset import BsdsDataset, NyudDataset, VOCDataset
from tester import test_bsds, test_nyud
from trainer import train_one_epoch
from utils import get_logger, load_checkpoint, save_checkpoint, get_model_parm_nums


def get_parser():
    parser = argparse.ArgumentParser(description="GCB-Net training/testing")
    parser.add_argument("--seed", default=1, type=int, help="seed for initialization")
    parser.add_argument("--test", default=False, help="Only test the model", action="store_true")
    parser.add_argument("--ms", default=False, help="Multi-scale test the model", action="store_true")
    parser.add_argument("--train_batch_size", default=8, type=int, metavar="N", help="training batch size")
    parser.add_argument("--test_batch_size", default=1, type=int, metavar="N", help="testing batch size")
    parser.add_argument("--num_workers", default=4, type=int, metavar="N", help="number of workers")
    parser.add_argument("--sampler_num", default=30000, type=int, metavar="N", help="samples per epoch")
    parser.add_argument("--epochs", default=40, type=int, metavar="N", help="number of total epochs to run")
    parser.add_argument(
        "--lr", "--learning_rate", default=1e-4, type=float, metavar="LR", help="initial learning rate", dest="lr"
    )
    parser.add_argument(
        "--lr_stepsize", default=5, type=int, metavar="N", help="decay lr by a factor every lr_stepsize epochs"
    )
    parser.add_argument("--lr_gamma", default=0.1, type=float, metavar="F", help="learning rate decay factor (gamma)")
    parser.add_argument("--momentum", default=0.9, type=float, metavar="F", help="momentum")
    parser.add_argument(
        "--weight_decay", "--wd", default=0.0005, type=float, metavar="F", help="weight decay (default: 0.0005)"
    )
    parser.add_argument("--print_freq", "-p", default=500, type=int, metavar="N", help="print frequency (default: 500)")
    parser.add_argument(
        "--resume", default="", type=str, metavar="PATH", help="path to latest checkpoint (default: none)"
    )
    parser.add_argument("--store_folder", default="./output", type=str, metavar="PATH", help="path to store folder")
    parser.add_argument("--dataset_type", default="BSDS", choices=["BSDS", "NYUD", "VOC"], help="dataset to use")
    parser.add_argument(
        "--dataset", default="./data/BSDS500_flipped_rotated", type=str, metavar="PATH", help="path to dataset"
    )
    parser.add_argument(
        "--optimizer_method", default="Adam", type=str, metavar="OPT", help="optimizer method (default: Adam)"
    )
    parser.add_argument("--loss", default="Mixed", type=str, metavar="LOSS", help="loss method (the paper's mixed loss)")

    args = parser.parse_args()

    return args


def build_test_dataset(args):
    if args.dataset_type == "BSDS":
        return BsdsDataset(dataset_path=args.dataset, flag="test")
    elif args.dataset_type == "NYUD":
        return NyudDataset(dataset_path=args.dataset, flag="test")
    elif args.dataset_type == "VOC":
        return VOCDataset(dataset_path=args.dataset, flag="test")


def build_train_dataset(args, sampler_num):
    if args.dataset_type == "BSDS":
        return BsdsDataset(dataset_path=args.dataset, flag="train", sub_sample=sampler_num)
    elif args.dataset_type == "NYUD":
        return NyudDataset(dataset_path=args.dataset, flag="train", sub_sample=sampler_num)
    elif args.dataset_type == "VOC":
        return VOCDataset(dataset_path=args.dataset, flag="train", sub_sample=sampler_num)


def run_test(test_loader, model, args, save_dir, logger, device):
    if args.dataset_type == "BSDS":
        test_bsds(test_loader, model, save_dir=save_dir, logger=logger, device=device, multi_scale=args.ms)
    else:
        test_nyud(test_loader, model, save_dir=save_dir, logger=logger, device=device)


def main():
    args = get_parser()

    # Set random seeds
    if args.seed > 0:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    current_dir = os.path.abspath(os.path.dirname(__file__))
    store_dir = os.path.join(current_dir, args.store_folder)
    if not os.path.isdir(store_dir):
        os.makedirs(store_dir)
    now_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    logger = get_logger(os.path.join(store_dir, "log-{}.txt".format(now_str)))

    # 1. Data
    test_dataset = build_test_dataset(args)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=True,
    )

    # 2. Network
    model = GCBNet().to(device)
    model = nn.DataParallel(model)
    logger.info("The number of parameters: {:.2f}M".format(get_model_parm_nums(model)))
    logger.info(args)

    # 3. Optimizer
    opt = None
    if args.optimizer_method == "Adam":
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer_method == "SGD":
        opt = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimizer_method == "AdamW":
        opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 4. Learning rate schedule
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer=opt, step_size=args.lr_stepsize, gamma=args.lr_gamma)

    # 5. Loss function
    loss = Loss(args.loss).to(device)

    # 6. Train / test
    if args.resume:
        load_checkpoint(model, path=args.resume)

    if args.test is True:
        run_test(
            test_loader,
            model,
            args,
            save_dir=os.path.join(store_dir, "test"),
            logger=logger,
            device=device,
        )
    else:
        train_epoch_losses = []
        for epoch in range(args.epochs):
            if epoch == 0:
                logger.info("Initial test...")
                run_test(
                    test_loader,
                    model,
                    args,
                    save_dir=os.path.join(store_dir, "initial_test"),
                    logger=logger,
                    device=device,
                )

            # Re-sample the training set every epoch
            train_dataset = build_train_dataset(args, args.sampler_num)
            train_loader = DataLoader(
                train_dataset,
                batch_size=args.train_batch_size,
                shuffle=True,
                drop_last=True,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            train_epoch_loss = train_one_epoch(
                train_loader,
                model,
                opt,
                lr_scheduler,
                args.print_freq,
                args.epochs,
                epoch,
                save_dir=os.path.join(store_dir, "epoch-{}-train".format(epoch + 1)),
                logger=logger,
                device=device,
                loss=loss,
            )
            run_test(
                test_loader,
                model,
                args,
                save_dir=os.path.join(store_dir, "epoch-{}-test".format(epoch + 1)),
                logger=logger,
                device=device,
            )
            lr_scheduler.step()
            # Save the model
            save_checkpoint(
                state={"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch},
                path=os.path.join(store_dir, "epoch-{}-ckpt.pt".format(epoch + 1)),
            )
            # Collect the loss of each epoch
            train_epoch_losses.append(train_epoch_loss)


if __name__ == "__main__":
    main()
