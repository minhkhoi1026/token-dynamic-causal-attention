import os
import warnings

warnings.filterwarnings("ignore")

import math
import torch
import time
import tqdm

from graphsmoe.config.config import PARAMS_CONFIG
from graphsmoe.data.c4_data import get_train_val_test_data
from graphsmoe.models.models import TransformerSeq
from graphsmoe.core.trainer import _train_batch, train_iteration, full_eval
import wandb
from graphsmoe.utils.utils import (
    get_params,
    set_seed,
    set_up_env,
    get_optimizer_and_scheduler,
    load_checkpoint,
    save_checkpoint,
    create_exp_dir,
    freeze_gate_weight,
    Logger,
)


def launch(
    env_params,
    model_params,
    adapt_span_params,
    optim_params,
    data_params,
    trainer_params,
    wandb_params,
):
    # global val
    best_val_loss = None
    # ENVIRONMENT (device, distributed, etc.)
    set_up_env(env_params)
    device = env_params["device"]
    distributed = env_params["distributed"]
    resume = trainer_params["resume"]
    
    if distributed:
        # Use different seed for each process to avoid identical random sequences
        set_seed(1234 + env_params["rank"])
    else:
        set_seed(1234)
    
    wandb_flag = wandb_params["wandb_flag"]
    if wandb_flag and (distributed == False or env_params["rank"] == 0):
        wandb.init(project=wandb_params["project_name"], entity=wandb_params["wandb_entity"], name=wandb_params["job_name"])
        wandb.config.update(model_params)

    # DATA
    train_data, val_data, test_data = get_train_val_test_data(
        data_params=data_params,
        env_params=env_params,
        batch_size=trainer_params["batch_size"],
        device=device,
    )

    # MODEL
    model = TransformerSeq(
        vocab_size=data_params["vocab_size"],
        **model_params,
        adapt_span_params=adapt_span_params,
    )
    if distributed:
        local_rank = env_params["local_rank"]
        model = model.to(device)
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )
    else:
        model = torch.nn.DataParallel(model)
        model = model.to(device)

    # OPTIMIZER AND SCHEDULER
    optimizer, scheduler = get_optimizer_and_scheduler(
        model=model, optim_params=optim_params
    )

    # create logger
    logger = Logger()
    logging = create_exp_dir(trainer_params["checkpoint_path"])
    checkpoint_path = os.path.join(trainer_params["checkpoint_path"], "bests.pt")
    if distributed == False or env_params["rank"] == 0:
        logging(str(model))
        logging(f"Training Parameters:\n {trainer_params}")
        logging(f"Models Parameters:\n {model_params}")
        logging(f"Total of Parameters: {sum(p.numel() for p in model.parameters())}")
        logging(
            f"Total of Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )
        
    # resume training from last checkpoint if exists
    iter_init = load_checkpoint(
        checkpoint_path,
        model,
        optimizer,
        scheduler,
        logger,
        distributed,
        resume,
    )
    # fix gate
    if model_params["smoe_dropout"]:
        freeze_gate_weight(model)
    # calculate time
    start_time = time.time()
    
    # eval model
    if trainer_params["full_eval_mode"]:
        # evaluate the model on test data
        with torch.no_grad():
            loss_val = full_eval(
                model,
                optimizer,
                scheduler,
                val_data,
                model_params["block_size"],
                model_params["hidden_size"],
            )
            loss_test = full_eval(
                model,
                optimizer,
                scheduler,
                test_data,
                model_params["block_size"],
                model_params["hidden_size"],
            )
            if distributed:
                # collect results into rank0
                stats = torch.tensor([loss_val, loss_test]).to(device)
                torch.distributed.reduce(stats, 0)
                if env_params["rank"] == 0:
                    loss_val = stats[0] / env_params["world_size"]
                    loss_test = stats[1] / env_params["world_size"]
                    if ("enwik8" in data_params["data_path"]) or (
                        "text8" in data_params["data_path"]
                    ):
                        logging("Val: {:.3f} BPC".format(loss_val / math.log(2)))
                        logging("Test: {:.3f} BPC".format(loss_test / math.log(2)))
                    else:
                        logging("Val: {:.3f} PPL".format(math.exp(loss_val)))
                        logging("Test: {:.3f} PPL".format(math.exp(loss_test)))
                
                torch.distributed.barrier()
                if wandb_flag:
                    if env_params["rank"] == 0:
                        wandb_log_dict = {}            
                        loss_val = loss_val
                        loss_test = loss_test
                        wandb_log_dict.update({'best_valid_ppl':float(math.exp(loss_val)),'best_test_ppl':float(math.exp(loss_test))})
                        wandb.log(wandb_log_dict)
        return

    # Calculate total batches and evaluation intervals
    if trainer_params["nb_batches_per_iter"] != -1:
        nb_batches_per_iter = trainer_params["nb_batches_per_iter"]
    else:
        nb_batches_per_iter = math.ceil(train_data.size(1) / model_params["block_size"])
    
    total_batches = trainer_params["nb_iter"] * nb_batches_per_iter
    eval_interval_batches = max(1, int(0.05 * nb_batches_per_iter))  # 5% of batches per epoch
    
    if distributed == False or env_params["rank"] == 0:
        logging(f"Total epochs: {trainer_params['nb_iter']}")
        logging(f"Batches per epoch: {nb_batches_per_iter}")
        logging(f"Total batches: {total_batches}")
        logging(f"Evaluation interval: every {eval_interval_batches} batches ({eval_interval_batches/nb_batches_per_iter*100:.1f}% of epoch)")

    # Initialize training state
    train_pos = 0
    
    # Initialize cache for training only (validation uses its own cache in full_eval)
    train_h_cache = [
        torch.zeros(
            train_data.size(0),
            model.module.layers[layer_i].attn.attn.get_cache_size(),
            model_params["hidden_size"],
        ).to(device)
        for layer_i in range(model.module.attn_layer_count)
    ]

    # Training variables
    current_batch = 0
    recent_train_losses = []
    epoch_train_losses = []
    adj_update_interval = 1000
    
    # Start training loop - iterate through epochs and then batches
    for epoch in range(iter_init, trainer_params["nb_iter"]):
        if distributed == False or env_params["rank"] == 0:
            logging(f"Starting Epoch {epoch}")
        
        epoch_start_time = time.time()
        epoch_train_losses = []
        
        # Iterate through batches in this epoch
        for batch_idx in tqdm.tqdm(range(nb_batches_per_iter), desc=f"Epoch {epoch}"):
            current_batch += 1
            
            # Check if in gate adjustment warmup phase
            is_gate_adj_warmup = epoch < trainer_params["nb_gate_adj_warmup_iters"]
            
            # Set model to training mode
            model.train()
            
            # Prepare training batch
            X_train = train_data[:, train_pos : train_pos + model_params["block_size"]].contiguous().to(device)
            Y_train = train_data[:, train_pos + 1 : train_pos + model_params["block_size"] + 1].contiguous().to(device)
            
            # Training step
            batch_start_time = time.time()
            loss_train, train_h_cache = _train_batch(
                model=model,
                load_balance=model_params["load_balance"],
                optimizer=optimizer,
                scheduler=scheduler,
                X=X_train,
                Y=Y_train,
                h_cache=train_h_cache,
                eval_only=False,
                batch_split=trainer_params["batch_split"],
                is_gate_adj_warmup=is_gate_adj_warmup,
            )
            
            batch_time = time.time() - batch_start_time
            recent_train_losses.append(loss_train)
            epoch_train_losses.append(loss_train)
            
            # Update training position
            train_pos += model_params["block_size"]
            if train_pos >= train_data.size(1) - model_params["block_size"]:
                train_pos = 0  # Reset to beginning
                # Reset training cache
                for h in train_h_cache:
                    h.fill_(0)
            
            # Check if it's time to evaluate
            should_evaluate = (batch_idx + 1) % eval_interval_batches == 0
            
            # Always evaluate at the end of each epoch
            if batch_idx == nb_batches_per_iter - 1:
                should_evaluate = True
            
            if should_evaluate:
                # Run full validation evaluation
                if distributed == False or env_params["rank"] == 0:
                    logging(f"Running full validation at batch {current_batch}...")
                
                eval_start_time = time.time()
                model.eval()
                with torch.no_grad():
                    loss_val = full_eval(
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        data=val_data,
                        block_size=model_params["block_size"],
                        hidden_size=model_params["hidden_size"]
                    )
                eval_time = time.time() - eval_start_time
                
                # Calculate average training loss since last evaluation
                avg_train_loss = sum(recent_train_losses) / len(recent_train_losses)
                recent_train_losses = []
                
                # Handle distributed training
                if distributed:
                    stats = torch.tensor([avg_train_loss, loss_val]).to(device)
                    torch.distributed.reduce(stats, 0)
                    if env_params["rank"] == 0:
                        avg_train_loss = stats[0] / env_params["world_size"]
                        loss_val = stats[1] / env_params["world_size"]
                    else:
                        continue
                
                # Logging and saving (only for rank 0 or non-distributed)
                if distributed == False or env_params["rank"] == 0:
                    progress_pct = (current_batch / total_batches) * 100
                    epoch_progress = ((batch_idx + 1) / nb_batches_per_iter) * 100
                    
                    if wandb_flag:
                        wandb_log_dict = {
                            'train_ppl': float(math.exp(avg_train_loss)),
                            'valid_ppl': float(math.exp(loss_val)),
                            'epoch': epoch,
                            'batch': current_batch,
                            'epoch_progress': epoch_progress,
                            'total_progress': progress_pct,
                            'batch_time_ms': batch_time * 1000,
                            'eval_time_seconds': eval_time
                        }
                        wandb.log(wandb_log_dict)
                    
                    if ("enwik8" in data_params["data_path"]) or ("text8" in data_params["data_path"]):
                        msg_result = "Epoch {}/{} ({:.1f}%) | Batch {} | train: {:.3f} BPC | val: {:.3f} BPC | {:.1f}ms/batch | eval: {:.1f}s".format(
                            epoch + 1, trainer_params["nb_iter"], epoch_progress,
                            current_batch, avg_train_loss / math.log(2), loss_val / math.log(2), batch_time * 1000, eval_time
                        )
                    else:
                        msg_result = "Epoch {}/{} ({:.1f}%) | Batch {} | train: {:.3f} PPL | val: {:.3f} PPL | {:.1f}ms/batch | eval: {:.1f}s".format(
                            epoch + 1, trainer_params["nb_iter"], epoch_progress,
                            current_batch, math.exp(avg_train_loss), math.exp(loss_val), batch_time * 1000, eval_time
                        )
                    logging(msg_result)
                    
                    # Save best model
                    if (best_val_loss is None) or loss_val < best_val_loss:
                        best_val_loss = loss_val
                        save_checkpoint(
                            checkpoint_path,
                            epoch,
                            model,
                            optimizer,
                            scheduler,
                            logger,
                        )
                        if wandb_flag:
                            wandb.log({"best_val_loss": float(math.exp(best_val_loss))})
            else:
                # Log training progress less frequently when not evaluating
                if (batch_idx + 1) % (eval_interval_batches // 2) == 0:
                    if distributed == False or env_params["rank"] == 0:
                        epoch_progress = ((batch_idx + 1) / nb_batches_per_iter) * 100
                        logging(f"Epoch {epoch + 1}/{trainer_params['nb_iter']} ({epoch_progress:.1f}%) | Batch {current_batch} | train: {loss_train:.3f} | {batch_time*1000:.1f}ms")
        
            # update every adj_update_interval
            should_update_adj = (current_batch + 1) % adj_update_interval == 0 or current_batch == nb_batches_per_iter - 1
            if not is_gate_adj_warmup and should_update_adj:
                # Update adjacency matrices for gates that require per-epoch updates
                for name, m in model.named_modules():
                    if "PerEpochUpdate" in m.__class__.__name__:
                        m.update_adj()
        
        # Log epoch summary
        if distributed == False or env_params["rank"] == 0:
            epoch_time = time.time() - epoch_start_time
            avg_epoch_loss = sum(epoch_train_losses) / len(epoch_train_losses)
            
            if ("enwik8" in data_params["data_path"]) or ("text8" in data_params["data_path"]):
                epoch_msg = "=== Epoch {} Complete | Avg Train: {:.3f} BPC | Time: {:.1f}s ===".format(
                    epoch + 1, avg_epoch_loss / math.log(2), epoch_time
                )
            else:
                epoch_msg = "=== Epoch {} Complete | Avg Train: {:.3f} PPL | Time: {:.1f}s ===".format(
                    epoch + 1, math.exp(avg_epoch_loss), epoch_time
                )
            logging(epoch_msg)
            
            if wandb_flag:
                wandb.log({
                    'epoch_avg_train_ppl': float(math.exp(avg_epoch_loss)),
                    'epoch_time_seconds': epoch_time,
                    'epoch_complete': epoch + 1
                })

    # Final logging
    end_time = time.time()
    if wandb_flag and (distributed is False or env_params["rank"] == 0):
        wandb.log({
            "training_time": (end_time - start_time), 
            "final_best_val_loss": float(math.exp(best_val_loss)) if best_val_loss else None
        })
    logging(f"Training time total: {(end_time - start_time)/3600:.2f} hours")


if __name__ == "__main__":
    launch(**get_params(params_config=PARAMS_CONFIG))
