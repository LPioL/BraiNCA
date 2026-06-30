#!/usr/bin/env python3
"""
Queue-Based NCA Training Runner for 3x3 + LONG-RANGE CONNECTIONS
Runs multiple NCA training instances in parallel with 3x3 neighborhood + 2 long-range connections per cell

This version tests how adding long-range connections beyond the local neighborhood affects learning.
"""

import argparse
import os
import sys
import time
import json
import threading
import numpy as np
import pandas as pd
import concurrent.futures
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PREFERRED_PYTHON = Path("/Users/llopez06/.pyenv/versions/3.10.10/bin/python3")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_python_executable():
    return str(PREFERRED_PYTHON) if PREFERRED_PYTHON.exists() else sys.executable


def run_nca_training(instance_id, seed, output_base, args):
    """
    Run NCA training for a specific instance with 3x3 + Long-Range connections
    
    Args:
        instance_id: Instance number (0-19)
        seed: Random seed for this instance
        output_base: Base directory for outputs
    """
    print(f"🚀 Starting Instance {instance_id} with seed {seed} (3x3 + Long-Range)")
    
    # Create instance-specific output directory
    instance_dir = f"{output_base}/Instance_{instance_id:02d}_Seed_{seed}"
    os.makedirs(instance_dir, exist_ok=True)
    
    # Set environment variables for this instance
    env = os.environ.copy()
    env['PYTHONHASHSEED'] = str(seed)
    env.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
    
    # Command to run NCA training with 3x3 + Long-Range connections
    cmd = [
        get_python_executable(), 'code_morphogenesis/brainca_3x3_longrange.py',
        '--instance_id', str(instance_id),
        '--seed', str(seed),
        '--output_dir', instance_dir,
        '--hidden_channels', str(args.hidden_channels),
        '--grid_size', str(args.grid_size),
        '--num_episodes', str(args.num_episodes),
        '--num_steps', str(args.num_steps),
        '--noise_level', str(args.noise_level),
        '--optimizer', str(args.optimizer),
        '--learning_rate', str(args.learning_rate),
        '--weight_decay', str(args.weight_decay),
        '--loss_function', str(args.loss_function),
        '--early_stopping_threshold', str(args.early_stopping_threshold),
        '--early_stopping_extra_episodes', str(args.early_stopping_extra_episodes),
    ]
    
    print(f"  📁 Output: {instance_dir}")
    print(f"  🔧 Command: {' '.join(cmd)}")
    
    # Run the training
    try:
        import subprocess
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,

        )
        
        # Save output
        try:
            os.makedirs(instance_dir, exist_ok=True)
            with open(f"{instance_dir}/training_output.txt", 'w') as f:
                f.write(f"Instance {instance_dir} with seed {seed} (3x3 + Long-Range)\n")
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Return code: {result.returncode}\n")
                f.write(f"STDOUT:\n{result.stdout}\n")
                f.write(f"STDERR:\n{result.stderr}\n")
        except OSError as e:
            print(f"⚠️  Instance {instance_id}: failed to write training output log - {e}")
        
        if result.returncode == 0:
            print(f"✅ Instance {instance_id} completed successfully")
        else:
            print(f"❌ Instance {instance_id} failed (code: {result.returncode})")
            
    except subprocess.TimeoutExpired:
        print(f"⏰ Instance {instance_id} timed out after 2 hours")
    except Exception as e:
        print(f"💥 Instance {instance_id} crashed: {e}")

def consolidate_accuracy_data(output_base, num_instances, smoothing_window=15):
    """
    Consolidate accuracy data from all instances and create visualization
    
    Args:
        output_base: Base directory containing all instance results
        num_instances: Number of instances to process
        smoothing_window: Window size for rolling average smoothing (default: 15)
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("🔍 Collecting accuracy data from all instances...")
    
    # Collect all accuracy data
    all_accuracy_data = []
    instance_summaries = []
    
    for i in range(num_instances):
        # Look for instance directories dynamically since seed numbers may vary
        instance_pattern = f"Instance_{i:02d}_Seed_"
        matching_dirs = [d for d in os.listdir(output_base) if d.startswith(instance_pattern)]
        
        if not matching_dirs:
            print(f"⚠️  Instance {i} directory not found, skipping...")
            continue
        
        # Use the first (and should be only) matching directory
        instance_dir = f"{output_base}/{matching_dirs[0]}"
        
        # Extract the actual seed from the directory name
        seed_match = matching_dirs[0].split('_Seed_')
        if len(seed_match) > 1:
            actual_seed = int(seed_match[1])
        else:
            actual_seed = 42 + i  # fallback
        
        print(f"🔍 Instance {i}: Found directory {matching_dirs[0]} (Seed {actual_seed})")
        
        # The actual data is in a nested directory with timestamp
        # Look for the NCA_3x3_LongRange_* subdirectory
        nested_dirs = [d for d in os.listdir(instance_dir) if d.startswith('NCA_3x3_LongRange_')]
        if not nested_dirs:
            print(f"⚠️  Instance {i}: No NCA_3x3_LongRange subdirectory found")
            continue
        
        # Use the first (and should be only) nested directory
        actual_data_dir = f"{instance_dir}/{nested_dirs[0]}"
        print(f"🔍 Instance {i}: Found data in {nested_dirs[0]}")
            
        # Try to load epoch metrics
        epoch_metrics_path = f"{actual_data_dir}/epoch_metrics.json"
        if os.path.exists(epoch_metrics_path):
            try:
                with open(epoch_metrics_path, 'r') as f:
                    metrics = json.load(f)
                
                # Convert to DataFrame
                df = pd.DataFrame(metrics)
                df['instance_id'] = i
                df['seed'] = actual_seed
                all_accuracy_data.append(df)
                
                # Get final metrics AND best metrics achieved during training
                if len(metrics) > 0:
                    final_metric = metrics[-1]
                    
                    # Find the BEST accuracy achieved during training (not just final)
                    best_accuracy = max(metric['accuracy'] for metric in metrics)
                    best_episode = next(metric['episode'] for metric in metrics if metric['accuracy'] == best_accuracy)
                    
                    instance_summaries.append({
                        'instance_id': i,
                        'seed': actual_seed,
                        'final_episode': final_metric['episode'],
                        'final_accuracy': final_metric['accuracy'],
                        'best_accuracy': best_accuracy,  # NEW: Best accuracy achieved
                        'best_episode': best_episode,    # NEW: Episode where best was achieved
                        'final_loss': final_metric['loss'],
                        'total_episodes': len(metrics)
                    })
                
                print(f"✅ Instance {i}: Loaded {len(metrics)} metrics - Best: {best_accuracy:.1f}% at episode {best_episode}")
                
            except Exception as e:
                print(f"❌ Instance {i}: Failed to load metrics - {e}")
        else:
            print(f"⚠️  Instance {i}: No epoch_metrics.json found")
    
    if not all_accuracy_data:
        print("❌ No accuracy data found from any instance!")
        return
    
    # Combine all data
    combined_df = pd.concat(all_accuracy_data, ignore_index=True)
    
    # Save combined data
    combined_path = f"{output_base}/all_accuracy_data.csv"
    combined_df.to_csv(combined_path, index=False)
    print(f"💾 Combined accuracy data saved to: {combined_path}")
    
    # Save instance summaries
    summaries_df = pd.DataFrame(instance_summaries)
    summaries_path = f"{output_base}/instance_summaries.csv"
    summaries_df.to_csv(summaries_path, index=False)
    print(f"💾 Instance summaries saved to: {summaries_path}")
    
    # Create basic visualization
    create_accuracy_visualization(combined_df, output_base, smoothing_window)
    
    # Create advanced regression analysis
    create_trajectory_regression_visualization(output_base, combined_df, num_instances, smoothing_window)
    create_regression_visualization(output_base, summaries_df, num_instances)
    
    # Print comprehensive statistics
    print_comprehensive_statistics(instance_summaries, output_base)
    
    print(f"🎉 Data consolidation complete! Processed {len(instance_summaries)} instances")

def create_accuracy_visualization(data_df, output_base, smoothing_window=15):
    """Create accuracy visualization with smoothing"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("🎨 Creating accuracy visualization...")
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: Individual trajectories with smoothing
    for instance_id in data_df['instance_id'].unique():
        instance_data = data_df[data_df['instance_id'] == instance_id]
        
        # Apply rolling average smoothing
        smoothed_accuracy = instance_data['accuracy'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
        
        ax1.plot(instance_data['episode'], instance_data['accuracy'], alpha=0.3, linewidth=0.5)
        ax1.plot(instance_data['episode'], smoothed_accuracy, linewidth=1.5, label=f'Instance {instance_id}')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title(f'Individual Training Trajectories (Smoothed, window={smoothing_window})')
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot 2: Mean trajectory with confidence intervals
    episodes = sorted(data_df['episode'].unique())
    mean_accuracies = []
    std_accuracies = []
    
    for episode in episodes:
        episode_data = data_df[data_df['episode'] == episode]['accuracy']
        mean_accuracies.append(episode_data.mean())
        std_accuracies.append(episode_data.std())
    
    mean_accuracies = np.array(mean_accuracies)
    std_accuracies = np.array(std_accuracies)
    
    ax2.fill_between(episodes, mean_accuracies - std_accuracies, mean_accuracies + std_accuracies, alpha=0.3)
    ax2.plot(episodes, mean_accuracies, linewidth=2, color='red', label='Mean ± Std')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Mean Training Trajectory with Standard Deviation')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plot_path = f"{output_base}/accuracy_visualization.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Accuracy visualization saved to: {plot_path}")

def create_trajectory_regression_visualization(output_base, all_instances_df, total_simulations, smoothing_window=15):
    """Create visualization of accuracy trajectories over epochs with regression analysis"""
    
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats
    
    print("🔍 Creating trajectory regression visualization...")
    
    # Get BEST accuracies achieved during training for statistics (not final accuracies)
    best_accuracies = all_instances_df.groupby('instance_id')['accuracy'].max().values
    
    # Create the main trajectory plot with regression
    plt.figure(figsize=(16, 10))
    
    # Get the successful runs (98%+) based on BEST accuracy achieved
    successful_runs = all_instances_df.groupby('instance_id').apply(
        lambda x: x.loc[x['accuracy'].idxmax()] if x['accuracy'].max() >= 98 else None
    ).dropna()
    
    # Plot individual trajectories for SUCCESSFUL runs ONLY (98%+)
    print(f"🎨 Plotting {len(successful_runs)} successful trajectories only...")
    
    # Plot only successful trajectories
    colors = plt.cm.tab10(np.linspace(0, 1, len(successful_runs)))
    
    for i, (instance_id, run) in enumerate(successful_runs.iterrows()):
        # Find this instance's trajectory data
        run_trajectory = all_instances_df[all_instances_df['instance_id'] == instance_id]
        
        if len(run_trajectory) > 0:
            # Sort by episode to ensure proper smoothing
            run_trajectory = run_trajectory.sort_values('episode')
            
            # Apply smoothing using rolling average
            smoothed_accuracy = run_trajectory['accuracy'].rolling(window=smoothing_window, center=True, min_periods=1).mean()
            
            plt.plot(run_trajectory['episode'], smoothed_accuracy, 
                    color=colors[i % len(colors)], alpha=0.6, linewidth=1.5, 
                    label=f'Instance {instance_id}')
    
    print(f"📊 Using {len(successful_runs)} excellent runs (98%+) for regression analysis")
    
    # REGRESSION ANALYSIS: Fit a straight line to the successful trajectories
    print(f"🔧 Performing regression analysis on successful runs...")
    
    # Collect all data points from successful runs for regression
    all_successful_episodes = []
    all_successful_accuracies = []
    
    for instance_id, run in successful_runs.iterrows():
        run_trajectory = all_instances_df[all_instances_df['instance_id'] == instance_id]
        if len(run_trajectory) > 0:
            all_successful_episodes.extend(run_trajectory['episode'].values)
            all_successful_accuracies.extend(run_trajectory['accuracy'].values)
    
    # Perform linear regression on all successful run data
    if len(all_successful_episodes) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(all_successful_episodes, all_successful_accuracies)
        
        # Create regression line across the full episode range
        episode_range = np.linspace(0, max(all_successful_episodes), 100)
        regression_line = slope * episode_range + intercept
        
        # Plot regression line
        plt.plot(episode_range, regression_line, color='red', linewidth=4, linestyle='--', 
                 label=f'Linear Fit: y = {slope:.4f}x + {intercept:.2f}\nR² = {r_value**2:.3f}')
        
        print(f"✅ Regression analysis completed:")
        print(f"   Slope: {slope:.4f}, Intercept: {intercept:.2f}")
        print(f"   R²: {r_value**2:.3f}, p-value: {p_value:.4f}")
    
    # Add target line
    plt.axhline(y=98, color='green', linestyle=':', alpha=0.8, linewidth=3, label='Target (98%)')
    
    # Customize plot
    plt.xlabel('Episode', fontsize=14)
    plt.ylabel('Accuracy (%)', fontsize=14)
    plt.title(f'NCA Training Accuracy Trajectories - SUCCESSFUL Runs Only (98%+) with Regression Analysis\nSmoothed with {smoothing_window}-Episode Rolling Average', fontsize=16)
    plt.grid(True, alpha=0.3)
    
    # Show legend with regression line
    plt.legend(fontsize=12, loc='lower right')
    
    # Set y-axis to show full range
    plt.ylim(0, 100)
    
    plt.tight_layout()
    
    # Save the trajectory regression plot
    plot_path = f"{output_base}/trajectory_regression_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"🎨 Trajectory regression analysis saved to: {plot_path}")

def create_regression_visualization(output_base, all_instances_df, total_simulations):
    """Create comprehensive visualization with regression analysis for all simulations"""
    
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy import stats
    
    print("🔍 Creating regression analysis visualization...")
    
    # Create figure with subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 16))
    
    # 1. Best Accuracy Distribution with Regression (not final accuracy)
    best_accuracies = all_instances_df['best_accuracy'].values
    best_episodes = all_instances_df['best_episode'].values
    
    # Scatter plot with regression line
    ax1.scatter(best_episodes, best_accuracies, alpha=0.7, s=60, c='blue', edgecolors='black')
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(best_episodes, best_accuracies)
    line = slope * best_episodes + intercept
    ax1.plot(best_episodes, line, color='red', linewidth=3, linestyle='--', 
             label=f'Linear: y = {slope:.4f}x + {intercept:.2f}\nR² = {r_value**2:.3f}')
    
    # Add target line
    ax1.axhline(y=98, color='green', linestyle=':', alpha=0.7, linewidth=2, label='Target (98%)')
    
    ax1.set_xlabel('Episodes to Best Accuracy', fontsize=12)
    ax1.set_ylabel('Best Accuracy (%)', fontsize=12)
    ax1.set_title(f'Best Accuracy vs Training Episodes (n={total_simulations})\nLinear Regression Analysis', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # 2. Best Accuracy Distribution Histogram
    ax2.hist(best_accuracies, bins=15, alpha=0.7, color='skyblue', edgecolor='black', linewidth=1)
    ax2.axvline(np.mean(best_accuracies), color='red', linestyle='--', linewidth=2, 
                 label=f'Mean: {np.mean(best_accuracies):.1f}%')
    ax2.axvline(np.median(best_accuracies), color='orange', linestyle='--', linewidth=2,
                 label=f'Median: {np.median(best_accuracies):.1f}%')
    ax2.axvline(98, color='green', linestyle=':', linewidth=2, label='Target: 98%')
    
    ax2.set_xlabel('Best Accuracy (%)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title(f'Distribution of Best Accuracies (n={total_simulations})', fontsize=14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    
    # 3. Episodes Distribution with Regression
    ax3.scatter(best_accuracies, best_episodes, alpha=0.7, s=60, c='orange', edgecolors='black')
    
    # Linear regression (reversed)
    slope_ep, intercept_ep, r_value_ep, p_value_ep, std_err_ep = stats.linregress(best_accuracies, best_episodes)
    line_ep = slope_ep * best_accuracies + intercept_ep
    ax3.plot(best_accuracies, line_ep, color='red', linewidth=3, linestyle='--',
             label=f'Linear: y = {slope_ep:.2f}x + {intercept_ep:.0f}\nR² = {r_value_ep**2:.3f}')
    
    ax3.set_xlabel('Best Accuracy (%)', fontsize=12)
    ax3.set_ylabel('Episodes to Best Accuracy', fontsize=12)
    ax3.set_title(f'Training Episodes vs Best Accuracy (n={total_simulations})\nLinear Regression Analysis', fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=10)
    
    # 4. Summary Statistics Table
    ax4.axis('off')
    
    # Calculate additional statistics
    success_rate = np.sum(best_accuracies >= 98) / len(best_accuracies) * 100
    efficiency = np.mean(best_accuracies) / np.mean(best_episodes) * 1000  # Accuracy per 1000 episodes
    
    stats_text = f"""
    📊 COMPREHENSIVE ANALYSIS (n={total_simulations})
    ================================================
    
    🎯 ACCURACY STATISTICS:
    • Mean: {np.mean(best_accuracies):.1f}% ± {np.std(best_accuracies):.1f}%
    • Median: {np.median(best_accuracies):.1f}%
    • Range: {np.min(best_accuracies):.1f}% - {np.max(best_accuracies):.1f}%
    • Success Rate (≥98%): {success_rate:.1f}%
    
    ⏱️ TRAINING EFFICIENCY:
    • Mean Episodes: {np.mean(best_episodes):.0f} ± {np.std(best_episodes):.0f}
    • Median Episodes: {np.median(best_episodes):.0f}
    • Range: {np.min(best_episodes)} - {np.max(best_episodes)}
    • Efficiency: {efficiency:.2f}% per 1000 episodes
    
    📈 REGRESSION INSIGHTS:
    • Accuracy vs Episodes: R² = {r_value**2:.3f}
    • Episodes vs Accuracy: R² = {r_value_ep**2:.3f}
    • Correlation: {r_value:.3f}
    
    🎲 VARIABILITY:
    • CV Accuracy: {(np.std(best_accuracies)/np.mean(best_accuracies)*100):.1f}%
    • CV Episodes: {(np.std(best_episodes)/np.mean(best_episodes)*100):.1f}%
    """
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    
    # Save the comprehensive plot
    plot_path = f"{output_base}/comprehensive_regression_analysis.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"🎨 Comprehensive regression analysis saved to: {plot_path}")

def print_comprehensive_statistics(instance_summaries, output_base):
    """Print comprehensive statistics for all runs and successful runs only"""
    
    print("\n📊 COMPREHENSIVE STATISTICS:")
    print("=" * 60)
    
    if len(instance_summaries) > 0:
        best_accuracies = [s['best_accuracy'] for s in instance_summaries]
        best_episodes = [s['best_episode'] for s in instance_summaries]
        
        # Overall statistics
        accuracy_mean = np.mean(best_accuracies)
        accuracy_std = np.std(best_accuracies)
        accuracy_min = np.min(best_accuracies)
        accuracy_max = np.max(best_accuracies)
        
        episodes_mean = np.mean(best_episodes)
        episodes_std = np.std(best_episodes)
        episodes_min = np.min(best_episodes)
        episodes_max = np.max(best_episodes)
        
        # Calculate statistics for successful runs (98%+) separately
        successful_mask = [s['best_accuracy'] >= 98 for s in instance_summaries]
        successful_accuracies = [s['best_accuracy'] for i, s in enumerate(instance_summaries) if successful_mask[i]]
        successful_episodes = [s['best_episode'] for i, s in enumerate(instance_summaries) if successful_mask[i]]
        
        print(f"📈 ALL RUNS (including failures):")
        print(f"   Best accuracy - Mean: {accuracy_mean:.1f}%, Std: {accuracy_std:.1f}%")
        print(f"   Best accuracy - Min: {accuracy_min:.1f}%, Max: {accuracy_max:.1f}%")
        print(f"   Episodes to best - Mean: {episodes_mean:.0f}, Std: {episodes_std:.0f}")
        print(f"   Episodes to best - Min: {episodes_min}, Max: {episodes_max}")
        
        if successful_accuracies:
            print(f"\n🏆 SUCCESSFUL RUNS ONLY (98%+):")
            print(f"   Best accuracy - Mean: {np.mean(successful_accuracies):.1f}%, Std: {np.std(successful_accuracies):.1f}%")
            print(f"   Best accuracy - Min: {np.min(successful_accuracies):.1f}%, Max: {np.max(successful_accuracies):.1f}%")
            print(f"   Episodes to best - Mean: {np.mean(successful_episodes):.0f}, Std: {np.std(successful_episodes):.0f}")
            print(f"   Episodes to best - Min: {np.min(successful_episodes)}, Max: {np.max(successful_episodes)}")
            print(f"   Success rate: {len(successful_accuracies)}/{len(instance_summaries)} ({len(successful_accuracies)/len(instance_summaries)*100:.1f}%)")
        else:
            print(f"\n❌ No successful runs (98%+) found")
        
        # Save summary statistics to file
        summary_stats = {
            'total_instances': len(instance_summaries),
            'successful_instances': sum(successful_mask),
            'success_rate': float(sum(successful_mask) / len(instance_summaries) * 100),
            'best_accuracy': {
                'mean': float(accuracy_mean),
                'std': float(accuracy_std),
                'min': float(accuracy_min),
                'max': float(accuracy_max)
            },
            'episodes_to_best': {
                'mean': float(episodes_mean),
                'std': float(episodes_std),
                'min': int(episodes_min),
                'max': int(episodes_max)
            },
            'successful_runs_stats': {
                'count': len(successful_accuracies),
                'best_accuracy_mean': float(np.mean(successful_accuracies)) if successful_accuracies else 0.0,
                'best_accuracy_std': float(np.std(successful_accuracies)) if successful_accuracies else 0.0,
                'episodes_mean': float(np.mean(successful_episodes)) if successful_episodes else 0.0,
                'episodes_std': float(np.std(successful_episodes)) if successful_episodes else 0.0
            }
        }
        
        # Save to JSON
        with open(f"{output_base}/summary_statistics.json", 'w') as f:
            json.dump(summary_stats, f, indent=2)
        
        print(f"\n💾 Summary statistics saved to: summary_statistics.json")

def run_experiment(experiment_id, output_base, args, smoothing_window=15):
    """Run a single NCA training experiment with 3x3 + Long-Range connections"""
    
    print(f"🚀 Starting Experiment {experiment_id} (3x3 + Long-Range)...")
    
    # Generate random seed for this experiment
    seed = args.seed_start + experiment_id
    
    # Run the NCA training using the working function
    run_nca_training(experiment_id, seed, output_base, args)
    
    # Return the experiment directory for tracking
    experiment_dir = f"{output_base}/Instance_{experiment_id:02d}_Seed_{seed}"
    return experiment_dir

def consolidate_all_experiments(output_base, total_simulations, smoothing_window=15):
    """Consolidate data from all experiments into a final comprehensive analysis"""
    
    print("🔍 Consolidating data from all experiments...")
    
    # Use the working consolidation function
    consolidate_accuracy_data(output_base, total_simulations, smoothing_window)
    
    print("🎉 Overall consolidation complete!")

def main():
    """Main function to run NCA experiments using available cores with 3x3 + Long-Range connections"""
    
    print("🎯 Queue-Based NCA Training Runner - 3x3 + LONG-RANGE CONNECTIONS")
    print("=" * 70)

    parser = argparse.ArgumentParser(description="Run parallel 3x3 long-range morphogenesis batch")
    parser.add_argument("--total_simulations", type=int, default=50)
    parser.add_argument("--max_workers", type=int, default=10)
    parser.add_argument("--seed_start", type=int, default=42)
    parser.add_argument("--hidden_channels", type=int, default=16)
    parser.add_argument("--grid_size", type=int, default=16)
    parser.add_argument("--num_episodes", type=int, default=5000)
    parser.add_argument("--num_steps", type=int, default=35)
    parser.add_argument("--noise_level", type=float, default=0.05)
    parser.add_argument("--optimizer", type=str, default="Adam")
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--loss_function", type=str, default="CrossEntropyLoss")
    parser.add_argument("--early_stopping_threshold", type=float, default=98.0)
    parser.add_argument("--early_stopping_extra_episodes", type=int, default=0)
    parser.add_argument("--smoothing_window", type=int, default=15)
    args = parser.parse_args()

    total_simulations = args.total_simulations
    max_workers = args.max_workers

    print(f"🔧 Configuration:")
    print(f"   Total simulations: {total_simulations}")
    print(f"   Max workers (cores): {max_workers}")
    print(f"   Seeds: {args.seed_start} to {args.seed_start + total_simulations - 1}")
    print(f"   Neighborhood: 3x3 + 2 long-range connections per cell")
    print()
    
    # Create main output directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    output_base = f"results/Parallel_3x3_LongRange_{timestamp}"
    os.makedirs(output_base, exist_ok=True)
    
    print(f"📁 Output directory: {output_base}")
    
    # Save main configuration
    main_config = {
        'total_simulations': total_simulations,
        'max_workers': max_workers,
        'neighborhood_type': '3x3 + Long-Range',
        'timestamp': timestamp,
        'smoothing_window': args.smoothing_window,
        'seed_start': args.seed_start,
        'seed_end': args.seed_start + total_simulations - 1,
        'training_params': {
            'hidden_channels': args.hidden_channels,
            'grid_size': args.grid_size,
            'num_episodes': args.num_episodes,
            'num_steps': args.num_steps,
            'noise_level': args.noise_level,
            'optimizer': args.optimizer,
            'learning_rate': args.learning_rate,
            'weight_decay': args.weight_decay,
            'loss_function': args.loss_function,
            'early_stopping_threshold': args.early_stopping_threshold,
            'early_stopping_extra_episodes': args.early_stopping_extra_episodes,
        },
    }
    
    with open(f"{output_base}/main_config.json", 'w') as f:
        json.dump(main_config, f, indent=2)
    
    # Run experiments using ThreadPoolExecutor (cores pick up work as available)
    print(f"🚀 Starting {total_simulations} experiments with {max_workers} workers...")
    print("   Each core will pick up the next available experiment automatically")
    
    overall_start_time = time.time()
    
    # Create executor
    executor = ThreadPoolExecutor(max_workers=max_workers)
    
    interrupted = False
    try:
        # Submit initial batch of experiments (up to max_workers)
        futures = {}
        next_experiment = 0
        
        # Start initial batch
        for i in range(min(max_workers, total_simulations)):
            future = executor.submit(run_experiment, next_experiment, output_base, args)
            futures[future] = next_experiment
            next_experiment += 1
            print(f"🚀 Started Experiment {next_experiment-1} on core {i}")
        

        
        # Process completed experiments and start new ones
        completed_experiments = []
        while len(completed_experiments) < total_simulations:
            # Wait for any experiment to complete with timeout
            try:
                done, _ = concurrent.futures.wait(
                    futures.keys(), 
                    return_when=concurrent.futures.FIRST_COMPLETED,
                    timeout=30  # 30 second timeout
                )
                
                if not done:  # Timeout occurred
                    print(f"⏰ Waiting for experiments to complete... ({len(completed_experiments)}/{total_simulations} done)")
                    continue
                
                for future in done:
                    experiment_id = futures[future]
                    try:
                        result = future.result(timeout=10)  # 10 second timeout for result
                        if result:
                            completed_experiments.append(result)
                            print(f"✅ Experiment {experiment_id} completed: {result}")
                        else:
                            print(f"❌ Experiment {experiment_id} failed")
                    except concurrent.futures.TimeoutError:
                        print(f"⏰ Experiment {experiment_id} result timeout")
                    except Exception as e:
                        print(f"❌ Experiment {experiment_id} failed with error: {e}")
                    
                    # Remove completed future
                    del futures[future]
                    
                    # Start next experiment if available
                    if next_experiment < total_simulations:
                        future = executor.submit(run_experiment, next_experiment, output_base, args)
                        futures[future] = next_experiment
                        print(f"🚀 Started Experiment {next_experiment} on newly available core")
                        next_experiment += 1
                        
            except KeyboardInterrupt:
                print("\n🛑 Interrupted by user, shutting down...")
                interrupted = True
                break
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if interrupted:
        print("🛑 Batch interrupted; skipping consolidation.")
        raise SystemExit(130)
    
    # Calculate overall runtime
    overall_time = time.time() - overall_start_time
    hours = int(overall_time // 3600)
    minutes = int((overall_time % 3600) // 60)
    seconds = int(overall_time % 60)
    
    print(f"\n{'='*60}")
    print("🎉 ALL EXPERIMENTS COMPLETED!")
    print(f"{'='*60}")
    print(f"⏱️  Total runtime: {hours:02d}:{minutes:02d}:{seconds:02d}")
    print(f"📊 Completed experiments: {len(completed_experiments)}/{total_simulations}")
    print(f"📁 Results saved to: {output_base}")
    

    
    # Consolidate all experiments
    print(f"\n📊 Consolidating all experiment results...")
    consolidate_all_experiments(output_base, total_simulations, smoothing_window=args.smoothing_window)
    
    print(f"\n🎯 Queue-based NCA training complete!")
    print(f"📁 Final results: {output_base}")



if __name__ == "__main__":
    main() 
