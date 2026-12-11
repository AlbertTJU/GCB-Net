import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import PIL.Image as Image
import scipy.io as sio
from tqdm import tqdm
from utils import AverageMeter


def slide_sample(model, inputs, crop_size=(320, 320), stride=(240, 240)):
    """Perform sliding window inference on the input image.

    Args:
    - model: the edge detection network.
    - inputs (Tensor): input tensor of shape (batch_size, channels, height, width).
    - crop_size (tuple): size of the crop window (height, width).
    - stride (tuple): stride of the sliding window (height_stride, width_stride).

    Returns:
    - seg_logits (Tensor): prediction for the entire input, averaged on
      overlapping regions.
    """
    h_stride, w_stride = stride
    h_crop, w_crop = crop_size

    batch_size, _, h_img, w_img = inputs.size()
    out_channels = 1  # Single channel output

    # Calculate number of grid cells
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

    # Initialize prediction and count tensors
    preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
    count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))

    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)

            crop_img = inputs[:, :, y1:y2, x1:x2]
            crop_seg_logit = model(crop_img)

            preds += F.pad(crop_seg_logit, (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)))
            count_mat[:, :, y1:y2, x1:x2] += 1

    # Ensure all pixels have been predicted at least once
    assert (count_mat == 0).sum() == 0

    # Average predictions where there are overlaps
    seg_logits = preds / count_mat

    return seg_logits


def test_bsds(test_loader, model, save_dir, logger, device, multi_scale=True):
    """Test on BSDS500. Saves predictions as .png (for visualization) and
    .mat (for evaluation with the BSDS benchmark code)."""
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    model.eval()

    assert test_loader.batch_size == 1

    """--------------------single-scale test---------------------"""
    t_time = 0
    t_duration = 0
    length = test_loader.dataset.__len__()

    single_png_dir = os.path.join(save_dir, "single_png")
    if not os.path.isdir(single_png_dir):
        os.makedirs(single_png_dir)
    single_mat_dir = os.path.join(save_dir, "single_mat")
    if not os.path.isdir(single_mat_dir):
        os.makedirs(single_mat_dir)

    for batch_index, data in enumerate(tqdm(test_loader)):
        with torch.no_grad():
            images = data["images"].to(device)

            start_time = time.time()
            preds = slide_sample(model, images)
            preds = preds.detach().cpu().numpy().squeeze()  # H*W
            duration = time.time() - start_time
            t_time += duration
            t_duration += 1 / duration
            name = test_loader.dataset.lbl_list[batch_index]
            sio.savemat(os.path.join(single_mat_dir, "{}.mat".format(name)), {"result": preds})
            Image.fromarray((preds * 255).astype(np.uint8)).save(os.path.join(single_png_dir, "{}.png".format(name)))
    logger.info("single test:\t avg_time: {:.3f}, avg_FPS: {:.3f}".format(t_time / length, t_duration / length))

    if multi_scale:
        """-----------------------multi-scale test-----------------------"""
        t_time = 0
        t_duration = 0

        multi_png_dir = os.path.join(save_dir, "multi_png")
        if not os.path.isdir(multi_png_dir):
            os.makedirs(multi_png_dir)
        multi_mat_dir = os.path.join(save_dir, "multi_mat")
        if not os.path.isdir(multi_mat_dir):
            os.makedirs(multi_mat_dir)

        for batch_index, data in enumerate(tqdm(test_loader)):
            with torch.no_grad():
                images = data["images"]
                height, width = images.shape[2:]
                images_2x = F.interpolate(images, scale_factor=2, mode="bilinear", align_corners=True)
                images_half = F.interpolate(images, scale_factor=0.5, mode="bilinear", align_corners=True)

                start_time = time.time()

                images = images.to(device)
                preds = slide_sample(model, images)

                images_2x = images_2x.to(device)
                preds_2x = slide_sample(model, images_2x)
                preds_2x_down = F.interpolate(preds_2x, size=(height, width), mode="bilinear", align_corners=True)

                images_half = images_half.to(device)
                preds_half = slide_sample(model, images_half)
                preds_half_up = F.interpolate(preds_half, size=(height, width), mode="bilinear", align_corners=True)

                fuse_final = (preds + preds_2x_down + preds_half_up) / 3
                fuse_final = fuse_final.cpu().detach().numpy().squeeze()
                duration = time.time() - start_time
                t_time += duration
                t_duration += 1 / duration
                name = test_loader.dataset.lbl_list[batch_index]
                sio.savemat(os.path.join(multi_mat_dir, "{}.mat".format(name)), {"result": fuse_final})
                Image.fromarray((fuse_final * 255).astype(np.uint8)).save(
                    os.path.join(multi_png_dir, "{}.png".format(name))
                )
        logger.info("multi test:\t avg_time: {:.3f}, avg_FPS: {:.3f}".format(t_time / length, t_duration / length))


def test_nyud(test_loader, model, save_dir, logger, device):
    """Test on NYUD-V2 (single scale)."""
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)

    model.eval()

    assert test_loader.batch_size == 1

    t_time = 0
    t_duration = 0
    length = test_loader.dataset.__len__()

    png_dir = os.path.join(save_dir, "png")
    if not os.path.isdir(png_dir):
        os.makedirs(png_dir)
    mat_dir = os.path.join(save_dir, "mat")
    if not os.path.isdir(mat_dir):
        os.makedirs(mat_dir)

    for batch_index, data in enumerate(tqdm(test_loader)):
        with torch.no_grad():
            images = data["images"].to(device)

            start_time = time.time()
            preds = slide_sample(model, images)
            preds = preds.detach().cpu().numpy().squeeze()  # H*W
            duration = time.time() - start_time
            t_time += duration
            t_duration += 1 / duration
            name = test_loader.dataset.lbl_list[batch_index]
            sio.savemat(os.path.join(mat_dir, "{}.mat".format(name)), {"result": preds})
            Image.fromarray((preds * 255).astype(np.uint8)).save(os.path.join(png_dir, "{}.png".format(name)))
    logger.info("single test:\t avg_time: {:.3f}, avg_FPS: {:.3f}".format(t_time / length, t_duration / length))
