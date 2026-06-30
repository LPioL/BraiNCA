import csv
import json
import os
import random
import shutil
from datetime import datetime

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


def kernel_encoding(kernel_size: int) -> torch.Tensor:
    """Return normalized [dy, dx] offsets for every slot in an odd kernel."""
    radius = kernel_size // 2
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")
    pos = torch.stack([dy, dx], dim=-1).reshape(kernel_size * kernel_size, 2)
    return pos / max(radius, 1)


class AttentionAggregation(nn.Module):
    """
    Learnable attention mechanism for dynamic neighbor aggregation.
    Supports arbitrary odd kernel sizes (e.g., 3x3, 5x5).
    """
    def __init__(
        self,
        in_channels: int,
        kernel_size: int = 3,
        use_positional_encoding: bool = False,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.center_index = (kernel_size * kernel_size) // 2
        self.num_neighbors = kernel_size * kernel_size - 1
        self.pos_dim = 2 if use_positional_encoding else 0

        if use_positional_encoding:
            self.register_buffer(
                "kernel_pos",
                kernel_encoding(kernel_size),
                persistent=False,
            )
        else:
            self.kernel_pos = None

        self.attention_net = nn.Sequential(
            nn.Linear(in_channels * 2 + self.pos_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [H, W, C] tensor of cell states
        Returns:
            neighbor_avg: [H, W, C] attention-weighted neighbor states
        """
        H, W, C = hidden_states.shape
        hidden_reshaped = hidden_states.permute(2, 0, 1).unsqueeze(0)  # [1, C, H, W]

        patches = F.unfold(
            hidden_reshaped,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            stride=1,
        )  # [1, C*K*K, H*W]
        patches = patches.squeeze(0).transpose(0, 1)  # [H*W, C*K*K]
        patches = patches.reshape(H * W, C, self.kernel_size * self.kernel_size).permute(0, 2, 1)
        # patches is now [H*W, K*K, C], so spatial slot selection is explicit.

        center_features = patches[:, self.center_index, :]  # [H*W, C]

        neighbor_mask = torch.ones(
            self.kernel_size * self.kernel_size,
            dtype=torch.bool,
            device=hidden_states.device,
        )
        neighbor_mask[self.center_index] = False
        neighbor_features = patches[:, neighbor_mask, :]  # [H*W, num_neighbors, C]

        center_expanded = center_features.unsqueeze(1).expand(-1, self.num_neighbors, -1)
        concat = torch.cat([center_expanded, neighbor_features], dim=-1)

        if self.pos_dim:
            neighbor_pos = self.kernel_pos[neighbor_mask]
            neighbor_pos = neighbor_pos.unsqueeze(0).expand(H * W, -1, -1)
            concat = torch.cat([concat, neighbor_pos], dim=-1)

        concat_flat = concat.reshape(-1, 2 * C + self.pos_dim)

        scores = self.attention_net(concat_flat).view(-1, self.num_neighbors, 1)
        weights = F.softmax(scores, dim=1)
        weighted_neighbors = (neighbor_features * weights).sum(dim=1)
        return weighted_neighbors.view(H, W, C)


class LongRangeAttention(nn.Module):
    """Attention mechanism for variable-number long-range neighbors."""
    def __init__(self, channels: int):
        super().__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(channels * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, center_state: torch.Tensor, neighbor_states: list) -> torch.Tensor:
        if not neighbor_states:
            return torch.zeros_like(center_state)

        neighbor_stack = torch.stack(neighbor_states, dim=0)  # [N, C]
        center_expanded = center_state.unsqueeze(0).expand(len(neighbor_states), -1)
        concat = torch.cat([center_expanded, neighbor_stack], dim=-1)  # [N, 2*C]
        scores = self.attention_net(concat)  # [N, 1]
        weights = F.softmax(scores, dim=0)  # [N, 1]
        return (weights * neighbor_stack).sum(dim=0)


def init_long_range_connections(
    grid_size: int,
    hub_ratio: float = 0.15,
    max_connections: int = 6,
    alpha: float = 2.0,
    min_distance: float = 2.0,
    min_distance_inclusive: bool = True,
):
    """Initialize long-range connections with a scale-free inspired distribution."""
    num_cells = grid_size * grid_size
    flat_indices = [(y, x) for y in range(grid_size) for x in range(grid_size)]

    num_hubs = max(1, int(num_cells * hub_ratio))
    hub_cells = random_sample(flat_indices, num_hubs)

    long_range_neighbors = [[[] for _ in range(grid_size)] for _ in range(grid_size)]
    incoming_weights = {idx: 1.0 for idx in flat_indices}

    for (y, x) in hub_cells:
        desired_deg = 0
        attempts = 0
        while desired_deg == 0 and attempts < 50:
            deg_sample = np.random.zipf(alpha)
            desired_deg = min(max_connections, int(deg_sample))
            attempts += 1
        if desired_deg == 0:
            desired_deg = 1

        connections = set()
        safety = 0
        while len(connections) < desired_deg and safety < 500:
            targets, weights = zip(*incoming_weights.items())
            ny, nx = random_choice_weighted(targets, weights)

            if (ny, nx) == (y, x):
                safety += 1
                continue

            dy = ny - y
            dx = nx - x
            actual_distance = np.sqrt(dy ** 2 + dx ** 2)

            too_close = actual_distance <= min_distance if min_distance_inclusive else actual_distance < min_distance
            if too_close:
                safety += 1
                continue

            if (ny, nx) in connections:
                safety += 1
                continue

            connections.add((ny, nx))
            incoming_weights[(ny, nx)] += 1.0
            safety += 1

        long_range_neighbors[y][x] = list(connections)

    for (y, x) in flat_indices:
        if (y, x) not in hub_cells:
            long_range_neighbors[y][x] = []

    stats = _build_long_range_stats(long_range_neighbors, hub_cells, hub_ratio, alpha, max_connections)
    return long_range_neighbors, stats


def _build_long_range_stats(long_range_neighbors, hub_cells, hub_ratio, alpha, max_connections):
    grid_size = len(long_range_neighbors)
    total_connections = sum(
        len(long_range_neighbors[y][x]) for y in range(grid_size) for x in range(grid_size)
    )
    cells_with_connections = sum(
        1 for y in range(grid_size) for x in range(grid_size) if long_range_neighbors[y][x]
    )
    max_hub_degree = max(
        (len(long_range_neighbors[y][x]) for y in range(grid_size) for x in range(grid_size)),
        default=0,
    )
    avg_connections_per_cell = total_connections / (grid_size * grid_size)
    avg_connections_per_hub = total_connections / max(1, len(hub_cells))

    return {
        "hub_ratio": hub_ratio,
        "alpha": alpha,
        "max_connections": max_connections,
        "total_connections": int(total_connections),
        "cells_with_connections": int(cells_with_connections),
        "avg_connections_per_cell": float(avg_connections_per_cell),
        "avg_connections_per_hub": float(avg_connections_per_hub),
        "max_hub_degree": int(max_hub_degree),
    }


def generate_smiley(grid_size: int = 16) -> np.ndarray:
    """Generate a target smiley face image with states {0, 1, 2}."""
    cy, cx = grid_size // 2, grid_size // 2
    Y, X = np.ogrid[:grid_size, :grid_size]

    face_radius = grid_size // 2 - 2
    face_mask = (X - cx) ** 2 + (Y - cy) ** 2 <= face_radius ** 2

    eye_size = 2
    eye_y = cy - 3
    eye_x_offset = 3

    left_eye_mask = (
        (Y >= eye_y) & (Y < eye_y + eye_size) &
        (X >= cx - eye_x_offset) & (X < cx - eye_x_offset + eye_size)
    )
    right_eye_mask = (
        (Y >= eye_y) & (Y < eye_y + eye_size) &
        (X >= cx + eye_x_offset - eye_size + 1) & (X <= cx + eye_x_offset)
    )

    mouth_height = 2
    mouth_width = 6
    mouth_y = cy + 2
    mouth_x_start = cx - mouth_width // 2
    mouth_mask = (
        (Y >= mouth_y) & (Y < mouth_y + mouth_height) &
        (X >= mouth_x_start) & (X < mouth_x_start + mouth_width)
    )

    target = np.zeros((grid_size, grid_size), dtype=np.int32)
    target[face_mask] = 1
    target[mouth_mask] = 2
    target[left_eye_mask] = 2
    target[right_eye_mask] = 2
    return target


def create_growth_animation(growth_history, target, save_path: str):
    """Create and save a growth animation GIF."""
    fig, ax = plt.subplots(figsize=(8, 8))

    def animate(frame):
        ax.clear()
        current_state = growth_history[frame]
        visible_states = current_state[..., :3]
        discrete_state = torch.argmax(visible_states, dim=-1)
        im = ax.imshow(discrete_state.cpu(), cmap="plasma", vmin=0, vmax=2)
        ax.set_title(f"Step {frame}")
        ax.axis("off")
        return [im]

    ani = animation.FuncAnimation(fig, animate, frames=len(growth_history), interval=100, blit=True)
    ani.save(save_path, writer="pillow", fps=10)
    plt.close()


def train_nca(
    model,
    target,
    num_episodes: int = 5000,
    device: str = "cpu",
    out_dir: str = "results",
    num_steps: int = 35,
    initial_noise: float = 0.3,
    accuracy_threshold: float = 98.0,
):
    """Train NCA model with cross-entropy loss."""
    print(f"🎯 Training for {num_episodes} episodes...")
    print(f"📈 Early stopping at {accuracy_threshold:.0f}% accuracy")

    model = model.to(device)
    target_long = target.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    training_history = []
    # Keep one fixed initial state for the whole training run so all episodes
    # optimize from the same starting condition.
    fixed_initial_state = torch.zeros(
        model.grid_size, model.grid_size, model.hidden_channels, device=device
    )
    fixed_initial_state[..., :] = torch.randn_like(fixed_initial_state) * initial_noise

    for episode in range(num_episodes):
        optimizer.zero_grad()

        initial_state = fixed_initial_state.clone()

        final_state, growth_history = model(initial_state, num_steps=num_steps)
        final_logits = final_state[..., :3]
        loss = criterion(final_logits.view(-1, 3), target_long.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        training_history.append(loss.item())

        if episode % 10 == 0:
            if episode > 0:
                with torch.no_grad():
                    test_state, test_growth_history = model(initial_state, num_steps=num_steps)
                    test_state = test_growth_history[-1]
                    test_discrete = model._discretize_visible_state(test_state)

                    correct = (test_discrete == target_long).sum().item()
                    total = target_long.numel()
                    accuracy = correct / total * 100

                    print(f"Episode {episode:4d}: Loss = {loss.item():.6f}, Accuracy = {accuracy:.1f}%")

                    if not hasattr(model, "epoch_metrics"):
                        model.epoch_metrics = []

                    model.epoch_metrics.append(
                        {
                            "episode": episode,
                            "loss": loss.item(),
                            "accuracy": accuracy,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                        }
                    )

                    # Create snapshot visualization every 10 epochs
                    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

                    def _safe_numpy(tensor):
                        try:
                            return tensor.cpu().numpy()
                        except RuntimeError:
                            return np.array(tensor.cpu().tolist())

                    ax1.imshow(_safe_numpy(initial_state[..., 0]), cmap="viridis")
                    ax1.set_title(f"Initial State (Episode {episode})")
                    ax1.axis("off")

                    ax2.imshow(_safe_numpy(test_discrete), cmap="plasma", vmin=0, vmax=2)
                    ax2.set_title(f"NCA Output (Episode {episode}, Acc: {accuracy:.1f}%)")
                    ax2.axis("off")

                    ax3.imshow(_safe_numpy(target_long), cmap="plasma", vmin=0, vmax=2)
                    ax3.set_title("Target Smiley Face")
                    ax3.axis("off")

                    plt.tight_layout()
                    plt.savefig(f"{out_dir}/snapshot_episode_{episode:04d}.png", dpi=150, bbox_inches="tight")
                    plt.close()

                    print(f"  Snapshot saved: snapshot_episode_{episode:04d}.png")

                    if accuracy >= accuracy_threshold and not hasattr(model, "target_reached"):
                        print(
                            f"🎯 TARGET REACHED! Accuracy: {accuracy:.1f}% at episode {episode}"
                        )
                        print("Continuing training for 1 more episode to capture final data point...")
                        model.target_reached = True
                        model.target_episode = episode

                        model_save_path = f"{out_dir}/model_episode_{episode:04d}_acc_{accuracy:.1f}.pth"
                        torch.save(
                            {
                                "episode": episode,
                                "model_state_dict": model.state_dict(),
                                "accuracy": accuracy,
                                "loss": loss.item(),
                                "hidden_channels": model.hidden_channels,
                                "grid_size": model.grid_size,
                                "attention_net_state_dict": model.attention_agg.attention_net.state_dict(),
                                "message_net_state_dict": model.message_net.state_dict()
                                if model.message_net is not None
                                else None,
                                "gru_state_dict": model.gru.state_dict(),
                                "refinement_state_dict": model.refinement.state_dict()
                                if getattr(model, "refinement", None) is not None
                                else None,
                            },
                            model_save_path,
                        )
                        print(f"✅ Model saved to: {model_save_path}")

                    if hasattr(model, "target_reached") and (episode - model.target_episode) >= 1:
                        print(
                            f"🎯 Training completed! Target reached at episode {model.target_episode}, continued for 1 more episode"
                        )
                        final_metrics = {
                            "final_episode": episode,
                            "final_accuracy": accuracy,
                            "final_loss": loss.item(),
                            "early_stopping_reason": "Reached accuracy threshold and continued for 1 episode",
                            "target_episode": model.target_episode,
                            "episodes_beyond_target": episode - model.target_episode,
                            "total_episodes_trained": episode + 1,
                        }
                        with open(f"{out_dir}/final_metrics.json", "w") as f:
                            json.dump(final_metrics, f, indent=2)
                        with open(f"{out_dir}/final_metrics.csv", "w", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow(["Metric", "Value"])
                            for key, value in final_metrics.items():
                                writer.writerow([key, value])
                        print("✅ Final metrics saved")
                        return model, training_history, episode + 1

    print("Training complete!")
    return model, training_history, num_episodes


def visualize_long_range_connections(model, out_dir: str, instance_id=None, seed=None):
    """Generate and save long-range connection visualizations."""
    try:
        long_range_neighbors = model.long_range_neighbors
        grid_size = model.grid_size

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

        connection_density = np.zeros((grid_size, grid_size))
        for y in range(grid_size):
            for x in range(grid_size):
                for ny, nx in long_range_neighbors[y][x]:
                    if 0 <= ny < grid_size and 0 <= nx < grid_size:
                        connection_density[ny, nx] += 1

        im1 = ax1.imshow(connection_density, cmap="viridis", interpolation="nearest")
        ax1.set_title(
            "Long-Range Connection Density\n(How many cells connect TO each position)",
            fontsize=14,
            fontweight="bold",
        )
        ax1.set_xlabel("X Position", fontsize=12)
        ax1.set_ylabel("Y Position", fontsize=12)
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label("Number of incoming connections", fontsize=12)

        ax2.set_xlim(-0.5, grid_size - 0.5)
        ax2.set_ylim(-0.5, grid_size - 0.5)
        ax2.set_aspect("equal")
        ax2.set_title(
            "Individual Long-Range Connections\n(Scale-free inspired distribution)",
            fontsize=14,
            fontweight="bold",
        )
        ax2.set_xlabel("X Position", fontsize=12)
        ax2.set_ylabel("Y Position", fontsize=12)

        for i in range(grid_size + 1):
            ax2.axhline(y=i - 0.5, color="lightgray", alpha=0.3, linewidth=0.5)
            ax2.axvline(x=i - 0.5, color="lightgray", alpha=0.3, linewidth=0.5)

        colors = plt.cm.tab20(np.linspace(0, 1, min(20, grid_size * grid_size)))
        color_idx = 0
        for y in range(grid_size):
            for x in range(grid_size):
                for ny, nx in long_range_neighbors[y][x]:
                    dy = ny - y
                    dx = nx - x
                    if 0 <= ny < grid_size and 0 <= nx < grid_size:
                        ax2.arrow(
                            x,
                            y,
                            dx,
                            dy,
                            head_width=0.3,
                            head_length=0.3,
                            fc=colors[color_idx % len(colors)],
                            ec=colors[color_idx % len(colors)],
                            alpha=0.7,
                            linewidth=1.5,
                        )
                color_idx += 1

        stats = model.long_range_stats
        stats_text = (
            f"Grid Size: {grid_size}×{grid_size}\n"
            f"Total Cells: {grid_size * grid_size}\n"
            f"Cells with Long-Range: {stats['cells_with_connections']} ({stats['cells_with_connections'] / (grid_size * grid_size) * 100:.1f}%)\n"
            f"Total Long-Range Connections: {stats['total_connections']}\n"
            f"Average Connections (per cell): {stats['avg_connections_per_cell']:.2f}\n"
            f"Average Connections (per hub): {stats['avg_connections_per_hub']:.2f}\n"
            f"Max Hub Degree: {stats['max_hub_degree']}\n"
            f"Distribution: Zipf(α={stats['alpha']})\n"
            f"Instance ID: {instance_id if instance_id is not None else 'N/A'}\n"
            f"Seed: {seed if seed is not None else 'N/A'}"
        )
        ax2.text(
            0.02,
            0.98,
            stats_text,
            transform=ax2.transAxes,
            fontsize=10,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        plt.tight_layout()
        viz_path = f"{out_dir}/longrange_connections_visualization.png"
        plt.savefig(viz_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ Long-range connections visualization saved to: {viz_path}")

        distances = []
        for y in range(grid_size):
            for x in range(grid_size):
                for ny, nx in long_range_neighbors[y][x]:
                    dy = ny - y
                    dx = nx - x
                    distances.append(np.sqrt(dy ** 2 + dx ** 2))

        print("\n📊 CONNECTION STATISTICS:")
        print(f"   Grid size: {grid_size}×{grid_size}")
        print(f"   Total cells: {grid_size * grid_size}")
        print(
            f"   Cells with long-range output: {stats['cells_with_connections']} ({stats['cells_with_connections'] / (grid_size * grid_size) * 100:.1f}%)"
        )
        print(f"   Total long-range connections: {stats['total_connections']}")
        print(f"   Average per cell: {stats['avg_connections_per_cell']:.2f}")
        print(f"   Average per hub cell: {stats['avg_connections_per_hub']:.2f}")
        print(f"   Max hub degree: {stats['max_hub_degree']}")

        if distances:
            distances = np.array(distances)
            print(f"   Average connection distance: {np.mean(distances):.2f} cells")
            print(f"   Min connection distance: {np.min(distances):.2f} cells")
            print(f"   Max connection distance: {np.max(distances):.2f} cells")
            print(f"   Connection distance std: {np.std(distances):.2f} cells")
        else:
            print("   No long-range connections generated (check hub ratio settings)")
    except Exception as exc:
        print(f"⚠️  Long-range visualization failed: {exc}")


def save_training_history_plot(training_history, out_dir: str, title: str):
    plt.figure(figsize=(10, 6))
    plt.plot(training_history)
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Cross-Entropy Loss")
    plt.yscale("log")
    plt.grid(True)
    plt.savefig(f"{out_dir}/training_loss.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_epoch_metrics(model, out_dir: str, run_params: dict):
    if not hasattr(model, "epoch_metrics"):
        return
    try:
        import pandas as pd
    except ImportError:
        pd = None

    with open(f"{out_dir}/epoch_metrics.json", "w") as f:
        json.dump(model.epoch_metrics, f, indent=2)
    if pd is not None:
        df = pd.DataFrame(model.epoch_metrics)
        df.to_csv(f"{out_dir}/epoch_metrics.csv", index=False)

    with open(f"{out_dir}/run_parameters.json", "w") as f:
        json.dump(run_params, f, indent=2)

    print(f"Training metrics saved to {out_dir}/")
    print("- epoch_metrics.json: Detailed metrics every 10 epochs")
    if pd is not None:
        print("- epoch_metrics.csv: CSV format for easy plotting")
    print("- run_parameters.json: Parameters used for this run")


def evaluate_and_save_final(
    trained_model,
    target,
    device,
    out_dir: str,
    num_steps: int = 35,
    initial_noise: float = 0.3,
):
    trained_model.eval()
    with torch.no_grad():
        initial_state = torch.zeros(
            trained_model.grid_size,
            trained_model.grid_size,
            trained_model.hidden_channels,
            device=device,
        )
        initial_state[..., :] = torch.randn_like(initial_state) * initial_noise

        final_state, growth_history = trained_model(initial_state, num_steps=num_steps)
        final_state = growth_history[-1]
        final_logits = final_state[..., :3]
        final_discrete = trained_model._discretize_visible_state(final_state)

        target_tensor = torch.tensor(target, dtype=torch.long, device=device)
        correct = (final_discrete == target_tensor).sum().item()
        total = target_tensor.numel()
        accuracy = correct / total * 100

        print("\nFinal Results:")
        print(f"Accuracy: {accuracy:.1f}%")
        print(
            f"Final logits range: [{final_logits.min().item():.3f}, {final_logits.max().item():.3f}]"
        )

        create_growth_animation(growth_history, target, f"{out_dir}/nca_growth.gif")

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
        ax1.imshow(initial_state[..., 0].cpu(), cmap="viridis")
        ax1.set_title("Initial State (Random Hidden)")
        ax1.axis("off")

        ax2.imshow(final_discrete.cpu(), cmap="plasma", vmin=0, vmax=2)
        ax2.set_title(f"Final NCA State (Accuracy: {accuracy:.1f}%)")
        ax2.axis("off")

        ax3.imshow(target, cmap="plasma", vmin=0, vmax=2)
        ax3.set_title("Target Smiley Face")
        ax3.axis("off")

        plt.tight_layout()
        plt.savefig(f"{out_dir}/final_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()

        print(f"\nResults saved to {out_dir}/")


def set_seed(seed: int):
    if seed is None:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)


def create_output_dir(prefix: str, instance_id=None, output_dir: str = None):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    instance_suffix = f"_Instance_{instance_id:02d}" if instance_id is not None else ""
    if output_dir:
        base_dir = output_dir
        out_dir = os.path.join(base_dir, f"{prefix}_{timestamp}{instance_suffix}")
        os.makedirs(out_dir, exist_ok=True)
        print(f"📁 Using specified base directory: {base_dir}")
        print(f"📁 Created timestamped subdirectory: {out_dir}")
    else:
        out_dir = f"results/{prefix}_{timestamp}{instance_suffix}"
        os.makedirs(out_dir, exist_ok=True)
        print(f"📁 Created default results directory: {out_dir}")
    return out_dir


def save_code_snapshot(out_dir: str, script_path: str, dest_name: str):
    code_dir = os.path.join(out_dir, "code")
    os.makedirs(code_dir, exist_ok=True)
    script_dest = os.path.join(code_dir, dest_name)
    shutil.copy2(script_path, script_dest)
    print(f"Script saved to: {script_dest}")


def random_sample(items, k):
    return random.sample(items, k) if k > 0 else []


def random_choice_weighted(targets, weights):
    return random.choices(targets, weights=weights, k=1)[0]
