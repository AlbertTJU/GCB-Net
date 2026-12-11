import os
import torch
import torchvision
from tqdm import tqdm
from utils import AverageMeter


class WarmupStepLR(torch.optim.lr_scheduler._LRScheduler):
    """Step decay with linear warmup in the first epochs."""

    def __init__(self, optimizer, warmup_epochs, warmup_ratio, step_size, gamma, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.warmup_ratio = warmup_ratio
        self.step_size = step_size
        self.gamma = gamma
        super(WarmupStepLR, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / self.warmup_epochs
            warmup_factor = self.warmup_ratio * (1 - alpha) + alpha
            return [base_lr * warmup_factor for base_lr in self.base_lrs]
        else:
            # Step decay
            return [
                base_lr * self.gamma ** ((self.last_epoch - self.warmup_epochs) // self.step_size)
                for base_lr in self.base_lrs
            ]


def train_one_epoch(train_loader, model, opt, lr_schd, print_freq, max_epoch, epoch, save_dir, logger, device, loss):
    """Train the network for one epoch."""
    # Create the directory for intermediate results
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    # Set the model to training mode
    model.train()

    # batch_loss_meter.sum: sum of all batch losses in this epoch
    # batch_loss_meter.avg: average batch loss of this epoch
    batch_loss_meter = AverageMeter()

    progress_bar = tqdm(train_loader, desc="Epoch:{}".format(epoch + 1))
    for batch_index, data in enumerate(progress_bar):
        images, labels = data["images"].to(device), data["labels"].to(device)
        # Zero the gradients before each iteration
        opt.zero_grad()
        preds = model(images)
        batch_loss = loss(preds, labels)
        # Backward pass and parameter update
        batch_loss.backward()
        opt.step()

        # Show loss
        progress_bar.set_postfix(train_loss_step="{:4f}".format(batch_loss.item()))

        # Record loss
        batch_loss_meter.update(batch_loss.item())
        if batch_index % print_freq == print_freq - 1:
            logger.info(
                (
                    "Training epoch:{}/{}, batch:{}/{} current iteration:{}, "
                    + "current batch batch_loss:{}, epoch average batch_loss:{}, learning rate list:{}."
                ).format(
                    epoch + 1,
                    max_epoch,
                    batch_index + 1,
                    len(train_loader),
                    lr_schd.last_epoch + 1,
                    batch_loss_meter.val,
                    batch_loss_meter.avg,
                    lr_schd.get_last_lr(),
                )
            )
            # Save the first image of the batch along with its prediction and label
            preds_and_edges = [preds] + [labels]
            height, width = preds_and_edges[0].shape[2:]
            interm_image = torch.zeros((len(preds_and_edges), 1, height, width))
            for i in range(len(preds_and_edges)):
                interm_image[i, 0, :, :] = preds_and_edges[i][0, 0, :, :]
            torchvision.utils.save_image(
                interm_image, os.path.join(save_dir, "batch-{}-1st-image.png".format(batch_index))
            )

    return batch_loss_meter.avg
