#!/bin/bash

folder="/root/khoinnm/graphSMoE"
if [ -d "$folder" ]; then
    echo "running on ICML cluster"
    datadir=/root/khoinnm/wikitext-103
else
    echo "running on FCluster"
    folder=/cm/archive/khoinnm1/graphSMoE
    datadir=/cm/shared/khoinnm1/datasets/wikitext103/wikitext-103
fi

wandb_key=$(cat wandb_key.secret)

# Create checkpoints directory
mkdir -p $folder/ckpts/

top_k=$2
n_experts=$3
wv_noise_std=$4
wv_noise_mode=$5

n_gpu=4

jobname=baseline_smoe-gblance-k$top_k-e$n_experts-wvnoisestd$wv_noise_std-$wv_noise_mode

args="
--data $datadir \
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
--niter 80 \
--batch-sz 48 \
--batch-split 2 \
--nbatches 1000 \
--distributed \
--checkpoint $folder/ckpts/$jobname \
--wandb-entity fpt-team \
--project-name graphSMoE \
--job-name $jobname \
--wandb-flag
--g_blance
--wv_noise_std $wv_noise_std
--wv_noise_mode $wv_noise_mode
"

echo Start training time
date
echo "Training ..."
# WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env $folder/train.py $args

echo "=============Evaluating========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo "=============Evaluating robustness========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode --data_file corpus_a1.pt

echo Finish time
date
