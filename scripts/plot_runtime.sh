folder="/root/khoi/graphSMoE"
if [ -d "$folder" ]; then
    echo "running on ICML cluster"
    datadir=/root/wikitext103/wt103/
else
    echo "running on FCluster"
    folder=/cm/archive/khoinnm1/graphSMoE
    datadir=/cm/shared/khoinnm1/datasets/wikitext103/wikitext-103
fi

setting=$1
norm_type=$2
if [ $setting -eq 1 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag=""
#else if
elif [ $setting -eq 2 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag=""
elif [ $setting -eq 3 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag="--gate_sym"
    g_balance_flag="--g_blance"
#else if
elif [ $setting -eq 4 ]; then
    # get alpha and beta as float from 3rd and 4th argument
    sym_flag=""
    g_balance_flag="--g_blance"
else
    echo "Invalid setting"
    exit 1
fi
wandb_key=$(cat wandb_key.secret)


mkdir -p $folder/ckpts/

gpu_indices=4


args="
--data $datadir \
--base_arch transformer \
--architecture sgsgsgsgsgsg \
--gate_norm_type $norm_type \
$sym_flag $g_balance_flag \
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
--batch-sz 2 \
--batch-split 2 \
--nbatches 1000 \
--distributed \
--checkpoint $folder/ckpts/ \
"


echo Start training time
date
echo "Training ..."
# WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$gpu_indices python plot_runtime_memory_test.py $args
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$gpu_indices python plot_runtime_memory_train_k.py $args
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=$gpu_indices python plot_runtime_memory_train_M.py $args


echo Finish time
date
