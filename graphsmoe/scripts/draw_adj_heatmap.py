import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
import argparse

def main():
    parser = argparse.ArgumentParser(description='Draw heatmap of adjacency matrix')
    parser.add_argument('--path', type=str, default='checkpoint.pth', help='path to checkpoint')
    args = parser.parse_args()
    
    model = torch.load(args.path)["model"]
    adj_mats = []
    for key in sorted(model.keys()):  # Sort keys to ensure order
        if 'adj' in key and "new" not in key:
            adj_mats.append((model[key].detach().cpu().numpy(), key))
    
    # Calculate number of columns (N/2)
    n_rows = 2
    n_cols = len(adj_mats) // 2
    
    # Create figure with appropriate size and spacing
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(10*n_cols, 8*n_rows))
    plt.subplots_adjust(hspace=0.3, wspace=0.2)  # Increased spacing for larger titles
    
    # Set font sizes
    TITLE_SIZE = 24  # Increased subfigure title size
    LABEL_SIZE = 18  # Increased axis label size
    TICK_SIZE = 14   # Added tick label size
    
    # Create subplots and draw heatmaps
    for i, (adj, key) in enumerate(adj_mats):
        # Calculate indices for row/column to get 1-2-3/4-5-6 ordering
        row_idx = i // n_cols  # Integer division to get row (0 for first 3, 1 for last 3)
        col_idx = i % n_cols   # Remainder to get column (0,1,2 for each row)
        
        # Create heatmap with annotations
        cbar = sns.heatmap(adj, 
                   ax=axs[row_idx, col_idx],
                   cmap='YlOrRd',
                   annot=True,  
                   fmt='.2f',
                   vmin=0, vmax=0.5,
                   annot_kws={'size': 8},  # Increased annotation size
                   cbar_kws={'label': 'Value'})  # Remove labelsize here
        
        # Set colorbar label font size separately
        cbar.collections[0].colorbar.ax.yaxis.label.set_fontsize(LABEL_SIZE)
        
        # Set larger title and axis labels
        axs[row_idx, col_idx].set_title(f'Layer {key.split(".")[2]}', fontsize=TITLE_SIZE, pad=20)
        axs[row_idx, col_idx].set_xlabel('Expert Index', fontsize=LABEL_SIZE, labelpad=10)
        axs[row_idx, col_idx].set_ylabel('Expert Index', fontsize=LABEL_SIZE, labelpad=10)
        
        # Increase tick label size
        axs[row_idx, col_idx].tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    
    # Add main title
    plt.suptitle(f'Adjacency Matrices Across Layers Epoch {os.path.splitext(os.path.basename(args.path))[0]}', 
                 size=36, y=0.98)  # Moved up a bit to accommodate larger subplot titles
    
    # Save figure with tight layout and high resolution
    save_path = os.path.splitext(args.path)[0] + '_adj_heatmap.png'
    plt.savefig(save_path, 
                bbox_inches='tight', 
                dpi=300)
    print(f"Saved heatmap to {save_path}")
    plt.close()

if __name__ == "__main__":
    main()
