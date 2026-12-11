#!/bin/bash
# Training on BSDS500 (augmented). See README.md for dataset preparation.
CUDA_VISIBLE_DEVICES=0 python main.py \
    --seed 42 \
    --train_batch_size 8 \
    --test_batch_size 1 \
    --num_workers 8 \
    --epochs 40 \
    --sampler_num 30000 \
    --lr 1e-4 --lr_stepsize 5 --lr_gamma 0.1 \
    --weight_decay 0.0005 \
    --print_freq 2000 \
    --optimizer_method Adam \
    --loss Mixed \
    --dataset_type BSDS \
    --dataset "./data/BSDS500_flipped_rotated" \
    --store_folder "./output/BSDS500"
