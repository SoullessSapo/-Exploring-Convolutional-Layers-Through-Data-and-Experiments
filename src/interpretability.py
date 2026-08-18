"""Interpretability utilities: Visualizing learned filters and activation feature maps."""

import torch
import matplotlib.pyplot as plt
import numpy as np


def plot_conv_filters(conv_layer, max_filters=16, save_path=None):
    """Visualizes the learned weights/kernels of a convolutional layer."""
    weights = conv_layer.weight.data.cpu()  # Shape: [Out_channels, In_channels, K_h, K_w]
    num_filters = min(weights.shape[0], max_filters)
    
    cols = min(8, num_filters)
    rows = (num_filters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).flatten()
    
    for i in range(num_filters):
        # Normalize filter weights between 0 and 1 for RGB plotting
        w = weights[i].numpy()
        if w.shape[0] == 3:  # 3 channels (RGB input)
            w = (w - w.min()) / (w.max() - w.min() + 1e-8)
            w = np.transpose(w, (1, 2, 0))
            axes[i].imshow(w)
        else:  # Single channel / Grayscale projection
            w_mean = np.mean(w, axis=0)
            axes[i].imshow(w_mean, cmap='viridis')
            
        axes[i].axis('off')
        axes[i].set_title(f"Filt {i+1}", fontsize=8)
        
    for j in range(num_filters, len(axes)):
        axes[j].axis('off')
        
    plt.suptitle("Learned Convolutional Filters (First Layer)", fontsize=12, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()


def plot_feature_maps(model, sample_tensor, layer_idx=0, max_maps=16, save_path=None):
    """Hooks an intermediate layer and plots activation feature maps for an input image."""
    model.eval()
    activations = []
    
    def hook_fn(module, input, output):
        activations.append(output.detach().cpu())
        
    # Attach hook to target layer
    target_layers = [m for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Sequential))]
    target_layer = target_layers[min(layer_idx, len(target_layers)-1)]
    hook = target_layer.register_forward_hook(hook_fn)
    
    with torch.no_grad():
        device = next(model.parameters()).device
        _ = model(sample_tensor.unsqueeze(0).to(device))
        
    hook.remove()
    feature_map = activations[0].squeeze(0)  # Shape: [C, H, W]
    num_maps = min(feature_map.shape[0], max_maps)
    
    cols = 4
    rows = (num_maps + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.array(axes).flatten()
    
    for i in range(num_maps):
        f_map = feature_map[i].numpy()
        axes[i].imshow(f_map, cmap='magma')
        axes[i].axis('off')
        axes[i].set_title(f"Map {i+1}", fontsize=9)
        
    for j in range(num_maps, len(axes)):
        axes[j].axis('off')
        
    plt.suptitle(f"Activation Maps for Layer: {target_layer.__class__.__name__}", fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.show()
