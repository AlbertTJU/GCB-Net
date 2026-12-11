import logging
import os.path as osp
import torch


def get_model_parm_nums(model):
    total = sum([param.numel() for param in model.parameters()])
    total = float(total) / 1e6
    return total


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter("[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s")
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


class AverageMeter(object):
    """Compute and store the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val):
        self.val = val
        self.sum += val
        self.count += 1
        self.avg = self.sum / self.count


def save_checkpoint(state, path="./checkpoint.pth"):
    """Save current state as checkpoint."""
    torch.save(state, path)


def load_checkpoint(net, opt=None, path="./checkpoint.pth"):
    """Load a previously saved checkpoint.

    :param net:  Network instance.
    :param opt:  Optimizer instance (optional).
    :param path: Path of checkpoint file.
    :return:     Checkpoint epoch number.
    """
    if osp.isfile(path):
        print("=> Loading checkpoint {}...".format(path))
        checkpoint = torch.load(path)
        net.load_state_dict(checkpoint["model"])
        if opt is not None:
            opt.load_state_dict(checkpoint["opt"])
        return checkpoint["epoch"]
    else:
        raise ValueError("=> No checkpoint found at {}.".format(path))
