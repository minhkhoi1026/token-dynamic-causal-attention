folder="/root/khoi/graphSMoE"
if [ -d "$folder" ]; then
    echo "running on ICML cluster"
    datadir=/root/wikitext103/wt103/
else
    echo "running on FCluster"
    folder=/cm/archive/khoinnm1/graphSMoE
    datadir=/cm/shared/khoinnm1/datasets/wikitext103/wikitext-103
fi

setting=$2
alpha=$3
beta=$4
norm_type=$5
niter_warmup=$6
if [ $setting -eq 1 ]; then
    sym_flag="--gate_sym"
    g_balance_flag=""
    jobname=graphglobalepoch-l-$setting-alpha$alpha-beta$beta-sym-$norm_type-nwarmup$niter_warmup-fixed
#else if
elif [ $setting -eq 2 ]; then
    sym_flag=""
    g_balance_flag=""
    jobname=graphglobalepoch-l-$setting-alpha$alpha-beta$beta-asym-$norm_type-nwarmup$niter_warmup-fixed
elif [ $setting -eq 3 ]; then
    sym_flag="--gate_sym"
    g_balance_flag="--g_blance"
    jobname=graphglobalepoch-l-$setting-alpha$alpha-beta$beta-sym-$norm_type-gblance-nwarmup$niter_warmup-fixed
#else if
elif [ $setting -eq 4 ]; then
    sym_flag=""
    g_balance_flag="--g_blance"
    jobname=graphglobalepoch-l-$setting-alpha$alpha-beta$beta-asym-$norm_type-gblance-nwarmup$niter_warmup-fixed
else
    echo "Invalid setting"
    exit 1
fi
wandb_key=$(cat wandb_key.secret)


mkdir -p $folder/ckpts/

n_gpu=4
gpu_indices=0,1,2,3

args="
--data $datadir \
--base_arch transformer \
--architecture sgsgsgsgsgsgsgsgsgsgsgsg \
--gate_name graph_global_per_epoch \
--gate_alpha $alpha \
--gate_beta $beta \
--gate_norm_type $norm_type \
--gate_softmax_temp 1 \
$sym_flag $g_balance_flag \
--niter_gate_adj_warmup $niter_warmup \
--nlayers 12 \
--hid-sz 512 \
--inner-hid-sz 512 \
--nheads 8 \
--block-sz 1024 \
--attn-span 2048 \
--dropout 0.1 \
--load_balance 0.01 \
--optim adam \
--lr 0.0007 \
--lr-warmup 5000 \
--niter 80 \
--batch-sz 24 \
--batch-split 2 \
--nbatches 1000 \
--distributed \
--checkpoint $folder/ckpts/$jobname \
--wandb-entity fpt-team \
--project-name graphSMoE \
--job-name $jobname \
--wandb-flag
"

echo "Training ..."
SETTING=$setting WANDB_API_KEY=$wandb_key CUDA_VISIBLE_DEVICES=$gpu_indices python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name $jobname

SETTING=$setting WANDB_API_KEY=$wandb_key CUDA_VISIBLE_DEVICES=$gpu_indices python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo Finish time
date
