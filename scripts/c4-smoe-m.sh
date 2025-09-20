#!/bin/bash

folder="/workspace/graphSMoE"
datadir=/data/c4-subsets/55b

wandb_key=$(cat wandb_key.secret)

# Create checkpoints directory
mkdir -p $folder/ckpts/

top_k=$2
n_experts=$3

n_gpu=4

jobname=c4-baseline_smoe-gblance-k$top_k-e$n_experts

args="
--data $datadir \
--data_file gpt2tok_c4_en_55B_text_document.bin \
--base_arch transformer \
--architecture sgsgsgsgsgsg \
--gate_name smoe \
--moe_top_k $top_k \
--moe_num_expert $n_experts \
--nlayers 6 \
--hid-sz 352 \
--inner-hid-sz 352 \
--nheads 8 \
--block-sz 512 \
--attn-span 1024 \
--dropout 0.1 \
--load_balance 0.01 \
--optim adam \
--lr 0.0007 \
--lr-warmup 4000 \
--niter 1 \
--batch-sz 64 \
--batch-split 2 \
--nbatches -1 \
--distributed \
--checkpoint $folder/ckpts/$jobname \
--wandb-entity fpt-team \
--project-name graphSMoE \
--job-name $jobname \
--wandb-flag
"

echo Start training time
date
echo "Training ..."
# SETTING=$setting WANDBd_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train_c4.py $args --job-name $jobname

echo "=============Evaluating========="
# SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train_c4.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo "=============Evaluating========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train_c4.py $args --job-name eval-$jobname  --resume --full-eval-mode --is_attacked_dataset


echo Finish time
date
