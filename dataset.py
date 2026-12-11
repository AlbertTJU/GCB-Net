from torch.utils.data import Dataset
import os
import glob
import numpy as np
import PIL.Image as Image
import torch.nn.functional as F
import transforms


def read_from_pair_txt(path, filename):
    """Read "image label" pairs from a .lst file."""
    with open(os.path.join(path, filename)) as f:
        lines = f.readlines()

    lines = [line.strip() for line in lines]
    pairs = [p.split(" ") for p in lines]
    pairs = [(os.path.join(path, pair[0]), os.path.join(path, pair[1])) for pair in pairs]

    return pairs


def crop_bsds(data):
    """Crop the extra pixel of BSDS500 images (481x481 -> 480x480)."""
    crop_result = data[:, :, 1 : data.shape[2], 1 : data.shape[3]]
    return crop_result


def restore_bsds(pred, height, width):
    """Restore the extra pixel of BSDS500 predictions."""
    restore_result = np.zeros((height, width))
    restore_result[1 : restore_result.shape[0], 1 : restore_result.shape[1]] = pred
    return restore_result


def pad_nyud(data):
    """Pad NYUD images to a size divisible by 32 (480x640 -> 487x640)."""
    pad_result = F.pad(data, pad=(0, 0, 7, 0), mode="reflect")
    return pad_result


def restore_nyud(pred, height, width):
    """Remove the padding of NYUD predictions."""
    restore_result = np.zeros((height, width))
    restore_result = pred[7 : pred.shape[0], :]
    return restore_result


class BsdsDataset(Dataset):
    """BSDS500 dataset.

    Expected layout of ``dataset_path``:
        image-train.lst          # "relative/img/path.jpg relative/label/path.png" per line
        images/test/*.jpg        # test images
    """

    def __init__(self, dataset_path="", flag="train", sub_sample=-1):
        self.dataset_dir = dataset_path
        self.flag = flag

        if self.flag == "train":
            pairs = read_from_pair_txt(self.dataset_dir, "image-train.lst")
            if sub_sample > 0:
                selected_indices = np.random.choice(len(pairs), sub_sample, replace=False)
                self.img_list = [pairs[i][0] for i in selected_indices]
                self.lbl_list = [pairs[i][1] for i in selected_indices]
            else:
                self.img_list = [img_name[0] for img_name in pairs]
                self.lbl_list = [img_name[1] for img_name in pairs]
        elif self.flag == "test":
            assert sub_sample <= 0
            self.img_list = glob.glob(os.path.join(self.dataset_dir, r"images/test/*.jpg"))
            self.lbl_list = [path.split("/")[-1][:-4] for path in self.img_list]

    def __len__(self):
        return len(self.img_list)

    def trans_in_train(self, sample):
        trans = transforms.Compose(
            [
                transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.5),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomCrop((320, 320)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        sample = trans(sample)
        return sample

    def trans_in_test(self, sample):
        trans = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        sample = trans(sample)
        return sample

    def __getitem__(self, index):
        image = Image.open(self.img_list[index])
        if self.flag == "train":
            label = np.array(Image.open(self.lbl_list[index]).convert("L"))  # HWC
            label = Image.fromarray(np.where(label >= 127.5, 1.0, 0.0).astype(np.float32))  # 0-255 -> binary {0, 1}
        elif self.flag == "test":
            label = Image.open(self.img_list[index])

        sample = {"images": image, "labels": label}

        if self.flag == "train":
            sample = self.trans_in_train(sample)
        else:
            sample = self.trans_in_test(sample)

        return sample


class NyudDataset(Dataset):
    """NYUD-V2 dataset (RGB or HHA feature images).

    Expected layout of ``dataset_path``:
        image-train.lst          # RGB pairs
        hha-train.lst            # HHA pairs
        images/test/*.png        # RGB test images
        hha/test/*.png           # HHA test images
    """

    def __init__(self, dataset_path="", flag="train", rgb=True, sub_sample=-1):
        self.dataset_dir = dataset_path
        self.flag = flag

        if self.flag == "train":
            if rgb:
                pairs = read_from_pair_txt(self.dataset_dir, "image-train.lst")
            else:
                pairs = read_from_pair_txt(self.dataset_dir, "hha-train.lst")

            if sub_sample > 0:
                selected_indices = np.random.choice(len(pairs), sub_sample, replace=False)
                self.img_list = [pairs[i][0] for i in selected_indices]
                self.lbl_list = [pairs[i][1] for i in selected_indices]
            else:
                self.img_list = [img_name[0] for img_name in pairs]
                self.lbl_list = [img_name[1] for img_name in pairs]

        elif self.flag == "test":
            if rgb:
                self.img_list = glob.glob(os.path.join(self.dataset_dir, r"images/test/*.png"))
            else:
                self.img_list = glob.glob(os.path.join(self.dataset_dir, r"hha/test/*.png"))
            self.lbl_list = [path.split("/")[-1][:-4] for path in self.img_list]

    def __len__(self):
        return len(self.img_list)

    def trans_in_train(self, sample):
        trans = transforms.Compose(
            [
                transforms.RandomCrop((320, 320)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        sample = trans(sample)
        return sample

    def trans_in_test(self, sample):
        trans = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        sample = trans(sample)
        return sample

    def __getitem__(self, index):
        image = Image.open(self.img_list[index])
        if self.flag == "train":
            label = np.array(Image.open(self.lbl_list[index]).convert("L"))  # HWC
            label = Image.fromarray(label.astype(np.float32) / 255.0)  # 0-255 -> 0-1
        elif self.flag == "test":
            label = Image.open(self.img_list[index])

        sample = {"images": image, "labels": label}

        if self.flag == "train":
            sample = self.trans_in_train(sample)
        else:
            sample = self.trans_in_test(sample)

        return sample


class VOCDataset(Dataset):
    """PASCAL VOC Context dataset, optionally combined with BSDS500 for training."""

    def __init__(self, dataset_path="", flag="train", sub_sample=-1):
        self.dataset_dir = dataset_path
        self.flag = flag

        if self.flag == "train":
            pairs = read_from_pair_txt(self.dataset_dir, "image-train.lst")
            if sub_sample > 0:
                selected_indices = np.random.choice(len(pairs), sub_sample, replace=False)
                self.img_list = [pairs[i][0] for i in selected_indices]
                self.lbl_list = [pairs[i][1] for i in selected_indices]
            else:
                self.img_list = [img_name[0] for img_name in pairs]
                self.lbl_list = [img_name[1] for img_name in pairs]

        elif self.flag == "test":
            assert sub_sample <= 0
            self.img_list = glob.glob(os.path.join(self.dataset_dir, r"images/test/*.jpg"))
            self.lbl_list = [path.split("/")[-1][:-4] for path in self.img_list]

    def __len__(self):
        return len(self.img_list)

    def trans(self, sample):
        trans = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        sample = trans(sample)
        return sample

    def __getitem__(self, index):
        image = Image.open(self.img_list[index])
        if self.flag == "train":
            label = np.array(Image.open(self.lbl_list[index]).convert("L"))  # HWC
            label = Image.fromarray(label.astype(np.float32) / 255.0)  # 0-255 -> 0-1
        elif self.flag == "test":
            label = Image.open(self.img_list[index])

        sample = {"images": image, "labels": label}
        sample = self.trans(sample)

        return sample
