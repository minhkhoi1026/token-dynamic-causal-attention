#!/bin/bash

folder="/root/khoi/graphSMoE"
if [ -d "$folder" ]; then
    echo "running on ICML cluster"
    datadir=/root/khoi/wikitext-103
else
    echo "running on FCluster"
    folder=/cm/archive/khoinnm1/graphSMoE
    datadir=/cm/shared/khoinnm1/datasets/wikitext103/wikitext-103
fi

wandb_key=$(cat wandb_key.secret)

# Create checkpoints directory
mkdir -p $folder/ckpts/

alpha_token=$2
top_k=$3
n_experts=$4

n_gpu=4

jobname=similarity_inform_smoe_raw-gblance-alpha$alpha_token-k$top_k-e$n_experts

args="
--data $datadir \
--base_arch transformer \
--architecture sgsgsgsgsgsg \
--gate_name similarity_inform_smoe \
--moe_top_k $top_k \
--moe_num_expert $n_experts \
--gate_alpha_token $alpha_token \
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
--niter 80 \
--batch-sz 48 \
--batch-split 2 \
--nbatches 1000 \
--distributed \
--g_blance \
--checkpoint $folder/ckpts/$jobname \
--wandb-entity fpt-team \
--project-name graphSMoE \
--job-name $jobname \
--wandb-flag
"

echo Start training time
date
echo "Training ..."
WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env $folder/train.py $args

echo "=============Evaluating========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo "=============Evaluating robustness========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode --data_file corpus_a1.pt

echo Finish time
date
