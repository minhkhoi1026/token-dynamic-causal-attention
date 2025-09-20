import os

PARAMS_CONFIG = {
    # env-specific
    "env_params": {
        "--distributed": {
            "action": "store_true",
            "default": False,
            "help": "enable distributed training."
            "(otherwise will use all available GPUs with dataparallel)",
            "dest": "distributed",
        },
        "--local_rank": {
            "type": int,
            "default": int(os.environ['LOCAL_RANK']),
            # "default": 0,
            "help": "used in distributed training",
            "dest": "local_rank",
        },
    },
    # data-specific
    "data_params": {
        "--data": {
            "type": str,
            "default": "data/text8",
            "help": "data location " "(must contain train.txt, valid.txt and test.txt)",
            "dest": "data_path",
        },
        "--data_name": {
            "type": str,
            "default": "text8",
            "help": "The name of dataset",
            "dest": "data_name",
        },
        "--data_file": {
            "type": str,
            "default": "corpus.pt",
            "help": "Name of the corpus file",
            "dest": "data_file",
        },
        "--is_attacked_dataset": {
            "action": "store_true",
            "default": False,
            "help": "Indicate if the dataset is attacked",
            "dest": "is_attacked_dataset",
        }
    },
    # model-specific
    "model_params": {
        "--hid-sz": {
            "type": int,
            "default": 256,
            "help": "hidden size (i.e. model size)",
            "dest": "hidden_size",
        },
        "--inner-hid-sz": {
            "type": int,
            "default": 1024,
            "help": "inner hidden size of FF layer",
            "dest": "inner_hidden_size",
        },
        "--nlayers": {
            "type": int,
            "default": 8,
            "help": "number of layers",
            "dest": "nb_layers",
        },
        "--block-sz": {
            "type": int,
            "default": 64,
            "help": "block size " "(the length of sequence to process in parallel)",
            "dest": "block_size",
        },
        "--nheads": {
            "type": int,
            "default": 2,
            "help": "number of self-attention heads",
            "dest": "nb_heads",
        },
        "--attn-span": {
            "type": int,
            "default": 32,
            "help": "length of the attention span",
            "dest": "attn_span",
        },
        "--dropout": {
            "type": float,
            "default": 0.2,
            "help": "dropout rate of ReLU and attention",
            "dest": "dropout",
        },
        "--architecture": {
            "type": str,
            "default": None,
            "help": "arch",
            "dest": "architecture",
        },
        "--base_arch": {
            "type": str,
            "default": None,
            "help": "arch",
            "dest": "base_arch",
        },
        "--smoe_dropout": {
            "action": "store_true",
            "default": False,
            "help": "enable SMoE-drop - Freeze gate",
            "dest": "smoe_dropout",
        },
        "--optimal_policy": {
            "action": "store_true",
            "default": False,
            "help": "Searching the best routing policy",
            "dest": "optimal_policy",
        },
        "--load_balance": {
            "type": float,
            "default": 1.0,
            "help": "Ratio of blance loss",
            "dest": "load_balance",
        },
        "--moe_top_k": {
            "type": int,
            "default": 2,
            "help": "Number of activate experts",
            "dest": "moe_top_k",
        },
        "--moe_num_expert": {
            "type": int,
            "default": 16,
            "help": "Number of experts",
            "dest": "moe_num_expert",
        },
        "--moe_num_shared_expert": {
            "type": int,
            "default": 0,
            "help": "Number of experts",
            "dest": "moe_num_shared_expert",
        },
        "--moe_num_null_expert": {
            "type": int,
            "default": 0,
            "help": "Number of experts",
            "dest": "moe_num_null_expert",
        },
        "--freq": {
            "type": float,
            "default": 0.03,
            "help": "Frequent for searching optimal policy",
            "dest": "freq",
        },
        "--freq_type": {
            "type": str,
            "default": "fix",
            "help": "Type of frequent for searching optimal policy. Choice: fix or function",
            "dest": "freq_type",
        },
        "--alpha": {
            "type": float,
            "default": 1.0,
            "help": "Impact of optimal loss",
            "dest": "alpha",
        },
        "--gate_name": {
            "type": str,
            "default": "smoe",
            "help": "Names of gates: smoe, smoe-dropout, xmoe, stablemoe",
            "dest": "gate_name",
        },
        "--act_experts": {
            "type": str,
            "default": "shuffle",
            "help": "Type to activate all experts: shuffle OR linear",
            "dest": "act_experts",
        },
        "--g_blance": {
            "action": "store_true",
            "default": False,
            "help": "Activate balance loss for router",
            "dest": "g_blance",
        },
        "--opt_blance": {
            "action": "store_true",
            "default": False,
            "help": "Activate blancing for optimal router",
            "dest": "opt_blance",
        },
        "--combine_gate": {
            "action": "store_true",
            "default": False,
            "help": "Utilize previous information for better consistancy",
            "dest": "combine_gate",
        },
        "--opt_loss": {
            "type": str,
            "default": "mse",
            "help": "Type of loss for optimal policy searching",
            "dest": "opt_loss",
        },
        "--gamma1": {
            "type": float,
            "default": 1.0,
            "help": "Adam decay parameter",
            "dest": "gamma1",
        },
        "--gamma2": {
            "type": float,
            "default": 1.0,
            "help": "Momentum learning rate",
            "dest": "gamma2",
        },
        "--mu": {
            "type": float,
            "default": 0.9,
            "help": "Momentum parameter",
            "dest": "mu",
        },
        "--beta1": {
            "type": float,
            "default": 0.9,
            "help": "ADAM parameter",
            "dest": "beta1",
        },
        "--beta2": {
            "type": float,
            "default": 0.999,
            "help": "ADAM parameter",
            "dest": "beta2",
        },
        "--gate_sym":{
            "action": "store_true",
            "default": False,
            "help": "Symmetric adjacency matrix",
            "dest": "gate_sym",
        },
        "--gate_norm_type": {
            "type": str,
            "default": "l2",
            "help": "normalization type for adj matrix, could be 'l1', 'l2', 'softmax'",
            "dest": "gate_norm_type",
        },
        "--gate_threshold": {
            "type": float,
            "default": 0.5,
            "help": "threshold for adj matrix",
            "dest": "gate_threshold",
        },
        "--gate_alpha": {
            "type": float,
            "default": 0.9,
            "help": "contribution rate of the adj matrix to overall expert",
            "dest": "gate_alpha",
        },
        "--gate_alpha_token": {
            "type": float,
            "default": 0.9,
            "help": "contribution rate of the token similarity matrix to overall token score",
            "dest": "gate_alpha_token",
        },
        "--gate_beta": {
            "type": float,
            "default": 0.9,
            "help": "moving average rate of the new and old adjacency matrix",
            "dest": "gate_beta",
        },
        "--gate_gamma": {
            "type": float,
            "default": 0.9,
            "help": "moving average rate of the previous and current smoe gate",
            "dest": "gate_gamma",
        },
        "--gate_softmax_temp": {
            "type": float,
            "default": 1.0,
            "help": "temperature for softmax normalization in gate",
            "dest": "gate_softmax_temp",
        },
        "--gate_adj_init_type": {
            "type": str,
            "default": "zeros",
            "help": "initialization type of gate adjacency matrix, could be 'zeros', 'uniform', 'kaiming', 'xavier'",
            "dest": "gate_adj_init_type",
        },
        "--gate_use_attn":{
            "action": "store_true",
            "default": False,
            "help": "Use attention in graph",
            "dest": "gate_use_attn",
        },
        "--use_layer_attn": {
            "action": "store_true",
            "default": False,
            "help": "Use cross layer attention",
            "dest": "use_layer_attn",
        },
        "--wv_noise_std": {
            "type": float,
            "default": 0.0,
            "help": "Standard deviation of noise added to value projection weights",
            "dest": "wv_noise_std",
        },
        "--wv_noise_mode": {
            "type": str,
            "default": "add",
            "help": "Mode of noise added to value projection weights: add | mul",
            "dest": "wv_noise_mode",
        },
    },
    # optimization-specific
    "optim_params": {
        "--lr": {"type": float, "default": 0.03, "help": "learning rate", "dest": "lr"},
        "--momentum": {
            "type": float,
            "default": 0.9,
            "help": "SGD momentum",
            "dest": "momentum",
        },
        "--optim": {
            "type": str,
            "default": "sgd",
            "help": "optimization method: sgd | adagrad",
            "dest": "optim",
        },
        "--lr-warmup": {
            "type": int,
            "default": 0,
            "help": "linearly increase LR from 0 " "during first lr_warmup updates",
            "dest": "lr_warmup",
        },
        "--grad-clip": {
            "type": float,
            "default": 0,
            "help": "[only works with adagrad!] "
            "clip gradient of each module parameters by a given "
            "value",
            "dest": "grad_clip",
        },
    },
    # trainer-specific
    "trainer_params": {
        "--batch-sz": {
            "type": int,
            "default": 64,
            "help": "batch size",
            "dest": "batch_size",
        },
        "--batch-split": {
            "type": int,
            "default": 1,
            "help": "split a batch into smaller parts to fit in GPU memory",
            "dest": "batch_split",
        },
        "--nbatches": {
            "type": int,
            "default": 1000,
            "help": "number of batches in each iteration",
            "dest": "nb_batches_per_iter",
        },
        "--niter": {
            "type": int,
            "default": 1000,
            "help": "number of iterations to train",
            "dest": "nb_iter",
        },
        "--niter_gate_adj_warmup": {
            "type": int,
            "default": 1,
            "help": "number of iterations to warmup gate adjacency matrix",
            "dest": "nb_gate_adj_warmup_iters",
        },
        "--checkpoint": {
            "type": str,
            "default": "",
            "help": "path to save/load model",
            "dest": "checkpoint_path",
        },
        "--resume": {
            "action": "store_true",
            "default": False,
            "help": "resume training",
            "dest": "resume",
        },
        "--pretrained_weight": {
            "type": str,
            "default": "",
            "help": "path to save/load model",
            "dest": "pretrained_weight",
        },
        "--full-eval-mode": {
            "action": "store_true",
            "default": False,
            "help": "do evaluation on the whole validation and the test data",
            "dest": "full_eval_mode",
        },
    },
    # adaptive attention span specific params
    "adapt_span_params": {
        "--adapt-span": {
            "action": "store_true",
            "default": False,
            "help": "enable adaptive attention span",
            "dest": "adapt_span_enabled",
        },
        "--adapt-span-loss": {
            "type": float,
            "default": 0,
            "help": "the loss coefficient for span lengths",
            "dest": "adapt_span_loss",
        },
        "--adapt-span-ramp": {
            "type": int,
            "default": 32,
            "help": "ramp length of the soft masking function",
            "dest": "adapt_span_ramp",
        },
        "--adapt-span-init": {
            "type": float,
            "default": 0,
            "help": "initial attention span ratio",
            "dest": "adapt_span_init",
        },
        "--adapt-span-cache": {
            "action": "store_true",
            "default": False,
            "help": "adapt cache size as well to reduce memory usage",
            "dest": "adapt_span_cache",
        },
    },
     "wandb_params": {
        "--project-name": {
            "type": str,
            "default": "project_name",
            "help": "wandb project name",
            "dest": "project_name",
        },
        "--job-name": {
            "type": str,
            "default": "job_name",
            "help": "wandb job name",
            "dest": "job_name",
        },
        "--wandb-entity": {
            "type": str,
            "default": "job_name",
            "help": "wandb job name",
            "dest": "wandb_entity",
        },
        "--wandb-flag": {
            "action": "store_true",
            "default": False,
            "help": "use wandb",
            "dest": "wandb_flag",
        },
    },
}
