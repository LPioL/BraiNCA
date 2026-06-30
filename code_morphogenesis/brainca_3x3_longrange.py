import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from code_morphogenesis.morphogenesis_common import (
    AttentionAggregation,
    LongRangeAttention,
    create_growth_animation,
    create_output_dir,
    evaluate_and_save_final,
    generate_smiley,
    init_long_range_connections,
    save_code_snapshot,
    save_epoch_metrics,
    save_training_history_plot,
    set_seed,
    train_nca,
    visualize_long_range_connections,
)


class BrainCA3x3LongRange(nn.Module):
    """
    2D Neural Cellular Automata with 3x3 neighborhood + 2 long-range connections
    Same structure as original nca_gnn_clean.py but with additional long-range connections
    """
    def __init__(self, grid_size=16, hidden_channels=16):
        super(BrainCA3x3LongRange, self).__init__()
        self.grid_size = grid_size
        self.hidden_channels = hidden_channels
        
        # Learnable message network to process concatenated self + neighbor information
        # Architecture: 32 → 64 → 32 → 16 (double input channels for self + neighbors)
        self.message_net = nn.Sequential(
            nn.Conv2d(self.hidden_channels * 2, 64, kernel_size=1),  # 32 → 64 (self + neighbors)
            nn.GELU(),
            nn.Conv2d(64, 32, kernel_size=1),                        # 64 → 32
            nn.GELU(),
            nn.Conv2d(32, self.hidden_channels, kernel_size=1)       # 32 → 16
        )
        
        # GRU for main recurrent update
        self.gru = nn.GRUCell(hidden_channels, hidden_channels)
        
        # Classical residual refinement block (instead of GRU2)
        self.refinement = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        
        # Attention-based neighbor aggregation
        self.attention_agg = AttentionAggregation(self.hidden_channels)
        
        # Attention for long-range connections (like Lunar Lander)
        self.long_range_attention = LongRangeAttention(self.hidden_channels)
        
        # Initialize random long-range connections for a subset of cells (scale-free inspired)
        self._init_long_range_connections()
        
        # Initialize weights
        self._init_weights()
    
    def _init_long_range_connections(self):
        """Initialize long-range connections for a subset of cells using a scale-free inspired distribution"""
        self.long_range_neighbors, self.long_range_stats = init_long_range_connections(
            grid_size=self.grid_size,
            hub_ratio=0.15,
            max_connections=6,
            alpha=2.0,
            min_distance=2.0,
            min_distance_inclusive=True,
        )
    
    def _init_weights(self):
        """Initialize GRU and message network weights with Xavier initialization"""
        # Initialize GRUCell weights
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Initialize refinement block weights
        for module in self.refinement.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Initialize message network weights
            for name, param in self.message_net.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
        
        # Initialize attention network weights
        for name, param in self.attention_agg.attention_net.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def _get_long_range_neighbors(self, y, x):
        """Get the 2 fixed long-range connections per cell"""
        return self.long_range_neighbors[y][x]
    
    def _discretize_visible_state(self, cell_state):
        """
        Get the predicted state from the first 3 channels of the cell state
        Same as original nca_gnn_clean.py
        """
        # Take argmax of the first 3 channels (visible states)
        visible_states = cell_state[..., :3]  # [H, W, 3]
        discrete_state = torch.argmax(visible_states, dim=-1)
        return discrete_state
    
    def forward(self, initial_state, num_steps):
        """
        Forward pass: Run NCA simulation for specified number of steps
        Same as original nca_gnn_clean.py but with additional long-range processing
        """
        current_state = initial_state.clone()
        growth_history = []
        
        for step in range(num_steps):
            # Step 1: Aggregate neighbor information using attention (Message Passing)
            neighbor_avg = self.attention_agg(current_state)
            
            # Step 2: Process long-range connections with ATTENTION (like Lunar Lander)
            long_range_contrib = torch.zeros_like(current_state)
            for y in range(self.grid_size):
                for x in range(self.grid_size):
                    long_range_neighbors = self._get_long_range_neighbors(y, x)
                    if long_range_neighbors:
                        neighbor_states = [current_state[ny, nx] for ny, nx in long_range_neighbors]
                        long_range_contrib[y, x] = self.long_range_attention(current_state[y, x], neighbor_states)
            
            # Step 3: Concatenate self state with neighbor information for separate processing
            # Concatenate along channel dimension: [H, W, C] + [H, W, C] = [H, W, 2C]
            self_neighbor_concat = torch.cat([current_state, neighbor_avg + long_range_contrib], dim=-1)  # [H, W, 2C]
            
            # Reshape for 2D convolution: [1, 2C, H, W]
            concat_reshaped = self_neighbor_concat.permute(2, 0, 1).unsqueeze(0)  # [1, 32, H, W]
            # Process through the learnable message network
            message = self.message_net(concat_reshaped)  # Shape: [1, C, H, W]
            # Reshape back for GRU: [H, W, C]
            message = message.squeeze(0).permute(1, 2, 0)
            
            # Step 4: Update all cells using GRU in parallel (Vectorized)
            # Reshape from [H, W, C] to [H*W, C] for batch processing
            batch_size = self.grid_size * self.grid_size
            current_flat = current_state.view(batch_size, self.hidden_channels)  # [H*W, C]
            message_flat = message.view(batch_size, self.hidden_channels)  # [H*W, C]
            
            # Step 4: Update all cells using chained GRUCells
            # The input is the processed message. The hidden state is the cell's current state.
            input_to_gru = message_flat
            hidden_state = current_flat

            # GRU update + classical residual refinement
            h1 = self.gru(input_to_gru, hidden_state)
            refined = self.refinement(h1)
            new_hidden_flat = h1 + refined  # Residual connection
            
            # Reshape back to [H, W, C]
            new_hidden_states = new_hidden_flat.view(self.grid_size, self.grid_size, self.hidden_channels)
            
            # Update current state
            current_state = new_hidden_states
            
            # Add noise to visible channels after the recurrent update (train + eval)
            current_state[..., :3] += torch.randn_like(current_state[..., :3]) * 0.05
            
            # Add training noise to encourage exploration (only during training)
            if self.training:
                noise = torch.randn_like(current_state) * 0.05
                current_state = current_state + noise
            
            # Store the complete state for visualization (first 3 channels are visible)
            # During training, don't detach to preserve gradients
            growth_history.append(current_state)
        
        return current_state, growth_history


 


def main():
    """Main function to run the NCA training and visualization - SAME AS ORIGINAL"""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train GNN-NCA model with 3x3 + Long-Range connections')
    parser.add_argument('--instance_id', type=int, default=None, help='Instance ID for multi-threaded runs')
    parser.add_argument('--seed', type=int, default=None, help='Random seed for reproducibility')
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (overrides default)")
    parser.add_argument("--hidden_channels", type=int, default=16, help="Hidden channel count")
    parser.add_argument("--grid_size", type=int, default=16, help="Grid size")
    parser.add_argument("--num_episodes", type=int, default=5000, help="Training episodes")
    parser.add_argument("--num_steps", type=int, default=35, help="NCA rollout steps")
    parser.add_argument("--noise_level", type=float, default=0.05, help="Recorded noise level metadata")
    parser.add_argument("--optimizer", type=str, default="Adam", help="Optimizer name metadata")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate metadata")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay metadata")
    parser.add_argument("--loss_function", type=str, default="CrossEntropyLoss", help="Loss name metadata")
    parser.add_argument("--early_stopping_threshold", type=float, default=98.0, help="Early stopping threshold metadata")
    parser.add_argument("--early_stopping_extra_episodes", type=int, default=0, help="Extra episodes after threshold metadata")
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    if args.seed is not None:
        set_seed(args.seed)
        print(f"🔧 Set random seed: {args.seed}")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    out_dir = create_output_dir(
        prefix="NCA_3x3_LongRange",
        instance_id=args.instance_id,
        output_dir=args.output_dir,
    )
    
    # Add instance info to output if running multi-threaded
    if args.instance_id is not None:
        print(f"🚀 Running as Instance {args.instance_id} with seed {args.seed}")
        print(f"📁 Instance output directory: {out_dir}")
    
    # Save the entire script file in a code subfolder
    save_code_snapshot(out_dir, os.path.abspath(__file__), "brainca_3x3_longrange.py")
    
    # Generate target image
    target = generate_smiley(grid_size=args.grid_size)
    print("Generated target smiley face")
    
    # Create model - SAME STRUCTURE AS ORIGINAL
    model = BrainCA3x3LongRange(grid_size=args.grid_size, hidden_channels=args.hidden_channels)
    print(f"Created BrainCA 3x3 + Long-Range model with {sum(p.numel() for p in model.parameters())} parameters and hidden_channels={args.hidden_channels}")
    
    print("🔍 Generating long-range connections visualization...")
    visualize_long_range_connections(model, out_dir, instance_id=args.instance_id, seed=args.seed)

    num_episodes = args.num_episodes
    trained_model, training_history, episodes_trained = train_nca(
        model,
        torch.tensor(target, dtype=torch.long),
        num_episodes=num_episodes,
        device=device,
        out_dir=out_dir,
    )
    
    if episodes_trained < num_episodes:
        print(f"🎯 Training stopped early at episode {episodes_trained} due to reaching 98% accuracy!")
    else:
        print(f"📊 Training completed all {episodes_trained} episodes")
    
    save_training_history_plot(training_history, out_dir, "BrainCA 3x3 + Long-Range Training Loss")

    run_params = {
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_episodes": num_episodes,
        "episodes_actually_trained": episodes_trained,
        "num_steps": args.num_steps,
        "noise_level": args.noise_level,
        "hidden_channels": model.hidden_channels,
        "grid_size": model.grid_size,
        "optimizer": args.optimizer,
        "loss_function": args.loss_function,
        "early_stopping": episodes_trained < num_episodes,
        "early_stopping_threshold": args.early_stopping_threshold,
        "early_stopping_extra_episodes": args.early_stopping_extra_episodes,
        "instance_id": args.instance_id,
        "random_seed": args.seed,
        "note": "3x3 neighborhood + 2 long-range connections per cell",
    }
    save_epoch_metrics(trained_model, out_dir, run_params)
    evaluate_and_save_final(trained_model, target, device, out_dir, num_steps=args.num_steps)


if __name__ == "__main__":
    main()
