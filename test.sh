#!/bin/bash
# Multi-scale testing on BSDS500 with a trained checkpoint.
CUDA_VISIBLE_DEVICES=0 python main.py \
    --test --ms \
    --seed 42 \
    --test_batch_size 1 \
    --num_workers 8 \
    --optimizer_method Adam \
    --loss Mixed \
    --dataset_type BSDS \
    --dataset "./data/BSDS500_flipped_rotated" \
    --store_folder "./output/BSDS500" \
    --resume "./output/BSDS500/epoch-40-ckpt.pt"
