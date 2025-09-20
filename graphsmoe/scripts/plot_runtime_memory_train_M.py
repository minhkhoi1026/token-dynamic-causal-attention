import gc
import os
import time
from matplotlib import pyplot as plt
import numpy as np
import torch.nn.functional as F
import torch
import pandas as pd
from graphsmoe.config import PARAMS_CONFIG
from graphsmoe.models import TransformerSeq
from graphsmoe.utils import get_params
from graphsmoe.data import _build_corpus

def create_h_cache(model, model_params, batch_size, device):
    h_cache_initial = []
    for layer in model.layers:
        if layer.use_attn:
            cache_size = layer.attn.attn.get_cache_size()
            h_cache = torch.rand(batch_size, cache_size, model_params['hidden_size'], device=device)
            h_cache_initial.append(h_cache)
    return h_cache_initial

def plot_ratios(df):
    metrics = [
        ('average_time (ms)', 'runtime_ratios_train_M.png'),
        ('max_memory (MB)', 'memory_ratios_train_M.png')
    ]
    
    # Create consistent line styles and colors for all plots
    expert_counts = sorted(df['num_expert'].unique())
    colors = plt.cm.viridis(np.linspace(0, 1, len(expert_counts)))
    
    # First create and save the legend separately
    fig_legend = plt.figure(figsize=(2, 2))
    legend_lines = []
    for num_expert, color in zip(expert_counts, colors):
        line = plt.Line2D([0], [0], color=color, marker='s', markersize=8, 
                         linewidth=3, label=f'M={num_expert}')
        legend_lines.append(line)
    
    fig_legend.legend(handles=legend_lines, loc='center')
    fig_legend.savefig('legend.png', dpi=500, bbox_inches='tight')
    plt.close(fig_legend)
    
    # Create the actual plots without legends
    for metric, filename in metrics:
        plt.figure(figsize=(5, 4))
        sequence_lengths = sorted(df['sequence_length'].unique())
        
        # Calculate and plot ratios for each number of experts
        for num_expert, color in zip(expert_counts, colors):
            ratios = []
            for seq_len in sequence_lengths:
                smoe_val = df[(df['gate_name'] == 'smoe') & 
                            (df['num_expert'] == num_expert) & 
                            (df['sequence_length'] == seq_len)][metric].values[0]
                graph_val = df[(df['gate_name'] == 'graph_global_per_epoch') & 
                            (df['num_expert'] == num_expert) & 
                            (df['sequence_length'] == seq_len)][metric].values[0]
                ratios.append(graph_val / smoe_val)
            
            plt.plot(sequence_lengths, ratios, marker='s', markersize=8, 
                    linewidth=3, color=color)
        
        # Customize plot appearance
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(sequence_lengths, rotation=45)
        
        # Save the plot
        plt.tight_layout()
        plt.savefig(filename, dpi=500, bbox_inches='tight')
        plt.close()


def measure_model_runtime():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # batch_size = 2
    # sequence_lengths = [256]
    # num_experts = [64]
    # gate_configs = ['smoe']
    batch_size = 2
    sequence_lengths = [512, 1024, 2048, (2048 + 4096) // 2, 4096]
    num_experts = [4, 16, 32, 64]
    top_k_values = [2]
    gate_configs = ['smoe', 'graph_global_per_epoch']
    results = []

    params = get_params(params_config=PARAMS_CONFIG)
    data_params = params['data_params']
    env_params = params['env_params']
    model_params_base = params['model_params']
    adapt_span_params = params['adapt_span_params']
    
    corpus = _build_corpus(**data_params, env_params=env_params)
    data_params["vocab_size"] = corpus.vocab_size

    adapt_span_params['adapt_span_enabled'] = False

    # if os.path.exists('model_runtime_results_train_M.csv'):
    #     df = pd.read_csv('model_runtime_results_train_M.csv')
    #     plot_ratios(df)
    #     return

    torch.manual_seed(1234)
    for num_expert in num_experts:
        for top_k in top_k_values:
            for seq_len in sequence_lengths:
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize(device)
                time.sleep(1)
                for gate_name in gate_configs:
                    model_params = model_params_base.copy()
                    model_params['gate_name'] = gate_name
                    model_params['moe_num_expert'] = num_expert
                    model_params['moe_top_k'] = top_k
                    model = TransformerSeq(
                        vocab_size=data_params['vocab_size'],
                        **model_params,
                        adapt_span_params=adapt_span_params
                    ).to(device)
                    model.train()  # Set model to training mode
                    
                    for layer in model.layers:
                        if layer.use_smoe and gate_name != 'smoe':
                            layer.smoe.gate.adj.data.uniform_(0, 1)
                    
                    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                    input_data = torch.randint(0, data_params['vocab_size'], (batch_size, seq_len), device=device)
                    target_data = torch.randint(0, data_params['vocab_size'], (batch_size, seq_len), device=device)
                    

                    # Measure memory for one forward + backward pass
                    optimizer.zero_grad()
                    h_cache = create_h_cache(model, model_params, batch_size, device)
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats(device)
                        torch.cuda.reset_accumulated_memory_stats(device)
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize(device)
                        time.sleep(1)
                    output, h_cache_next = model(input_data, h_cache, is_gate_adj_warmup=False, gate_alpha=None)
                    loss = F.nll_loss(output.view(-1, output.size(-1)), target_data.view(-1))
                    loss.backward()
                    optimizer.step()
                    if torch.cuda.is_available():
                        torch.cuda.synchronize(device)
                        max_memory = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    else:
                        max_memory = 0

                    # Timing loop for training steps
                    total_time = 0
                    for _ in range(20):
                        optimizer.zero_grad()
                        h_cache = create_h_cache(model, model_params, batch_size, device)
                        start_time = time.time()
                        output, h_cache_next = model(input_data, h_cache, is_gate_adj_warmup=False, gate_alpha=None)
                        loss = F.nll_loss(output.view(-1, output.size(-1)), target_data.view(-1))
                        loss.backward()
                        optimizer.step()
                        if torch.cuda.is_available():
                            torch.cuda.synchronize(device)
                        total_time += time.time() - start_time
                    avg_time = (total_time / 20) * 1000  # Convert to milliseconds

                    del model, input_data, target_data, h_cache, optimizer
                    for _ in range(3):
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize(device)
                        time.sleep(1)

                    results.append({
                        'gate_name': gate_name,
                        'sequence_length': seq_len,
                        'average_time (ms)': avg_time,
                        'max_memory (MB)': max_memory,
                        'num_expert': num_expert,
                        'moe_top_k': top_k
                    })
                    print(f"Gate: {gate_name}, Seq Len: {seq_len}, Time: {avg_time:.2f}ms, Memory: {max_memory:.2f}MB, Experts: {num_expert}")

    df = pd.DataFrame(results)
    df.to_csv('model_runtime_results_train_M.csv', index=False)
    plot_ratios(df)
    return df

if __name__ == '__main__':
    measure_model_runtime()
