folder="/root/khoi/graphSMoE"
datadir=/root/khoi/wikitext-103

setting=$2
alpha=$3
beta=$4
alpha_token=$5
norm_type=$6
niter_warmup=$7
top_k=$8
n_experts=$9
if [ $setting -eq 1 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag=""
    jobname=graphglobalepochsimilarityraw-m-$setting-alpha$alpha-beta$beta-sym-$norm_type-nwarmup$niter_warmup-k$top_k-e$n_experts
#else if
elif [ $setting -eq 2 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag=""
    jobname=graphglobalepochsimilarityraw-m-$setting-alpha$alpha-beta$beta-asym-$norm_type-nwarmup$niter_warmup-k$top_k-e$n_experts
elif [ $setting -eq 3 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag="--g_blance"
    jobname=graphglobalepochsimilarityraw-m-$setting-alpha$alpha-beta$beta-sym-$norm_type-gblance-nwarmup$niter_warmup-k$top_k-e$n_experts
#else if
elif [ $setting -eq 4 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag="--g_blance"
    jobname=graphglobalepochsimilarityraw-m-$setting-alpha$alpha-beta$beta-asym-$norm_type-gblance-nwarmup$niter_warmup-k$top_k-e$n_experts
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
--gate_name graph_global_per_epoch \
--gate_alpha $alpha \
--gate_alpha_token $alpha_token \
--gate_beta $beta \
--gate_norm_type $norm_type \
--gate_softmax_temp 5 \
$sym_flag $g_balance_flag \
--niter_gate_adj_warmup $niter_warmup \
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
SETTING=$setting WANDBd_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name $jobname

echo "=============Evaluating========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode

echo "=============Evaluating robustness========="
SETTING=$setting WANDB_API_KEY=$wandb_key python -m torch.distributed.launch --master_port $1 --nproc_per_node=$n_gpu --use_env train.py $args --job-name eval-$jobname  --resume --full-eval-mode --data_file corpus_a1.pt

echo Finish time
date
