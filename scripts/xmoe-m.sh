folder="/root/khoi/graphSMoE"
if [ -d "$folder" ]; then
    echo "running on ICML cluster"
    datadir=/root/khoi/wikitext-103
else
    echo "running on FCluster"
    folder=/cm/archive/khoinnm1/graphSMoE
    datadir=/cm/shared/khoinnm1/datasets/wikitext103/wikitext-103
fi

setting=$2
top_k=$3
n_experts=$4
if [ $setting -eq 1 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag=""
    jobname=baseline_xmoe-m-$setting-k$top_k-e$n_experts
#else if
elif [ $setting -eq 2 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag=""
    jobname=baseline_xmoe-m-$setting-k$top_k-e$n_experts
elif [ $setting -eq 3 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag="--g_blance"
    jobname=baseline_xmoe-m-$setting-g_blance-k$top_k-e$n_experts
#else if
elif [ $setting -eq 4 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag="--g_blance"
    jobname=baseline_xmoe-m-$setting-g_blance-k$top_k-e$n_experts
else
    echo "Invalid setting"
    exit 1
fi
wandb_key=$(cat wandb_key.secret)


mkdir -p $folder/ckpts/

n_gpu=4


args="
--data $datadir \
--base_arch transformer \
--architecture sgsgsgsgsgsg \
--moe_top_k $top_k \
--moe_num_expert $n_experts \
$g_balance_flag \
--gate_name xmoe \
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
"


echo Start training time
date
echo "Training ..."
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name $jobname

echo "=============Evaluating========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo "=============Evaluating robustness========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode --data_file corpus_a1.pt

echo Finish time
date
