"""
Evaluate SLA predictions against ground truth.

Usage:
    python evaluate.py --input INPUT.nc --target TARGET.nc --start-date YYYY-MM-DD

Examples:
    python evaluate.py --input sla_1112_1118.nc --target sla_1119_1125.nc --start-date 2024-11-19

Arguments:
    --input       Input NetCDF file (7 days for prediction)
    --target      Target NetCDF file (ground truth to compare)
    --start-date  Start date of predictions (YYYY-MM-DD)
    --model       Model weights file (default: best_model.pth)
    --output-dir  Output directory (default: evaluation)
"""
import argparse
import os
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
import numpy as np
import torch

from model import ConvLSTM
from utils import load_nc_data, MODEL_CONFIG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_days(model, input_data, num_days=7):
    """Predict SLA for multiple days using autoregressive approach."""
    input_data = np.nan_to_num(input_data)
    inputs = torch.Tensor(input_data[np.newaxis, :, np.newaxis, ...]).to(device)

    predictions = []
    for _ in range(num_days):
        with torch.no_grad():
            pred = model(inputs)
        predictions.append(pred.cpu().numpy())
        inputs = torch.cat([inputs[:, 1:], pred], dim=1)

    return np.concatenate(predictions, axis=1)


def calculate_rmse(predictions, targets):
    """
    Calculate RMSE for each prediction day.

    Returns:
        List of RMSE values, one per day
    """
    rmse_values = []
    for i in range(predictions.shape[1]):
        diff = predictions[0, i, 0, :, :] - targets[i]
        rmse = np.sqrt(np.mean(diff ** 2))
        rmse_values.append(rmse)
    return rmse_values


def plot_comparison(predictions, targets, latitude, longitude, start_date, output_file):
    """Plot side-by-side comparison: Truth vs Prediction."""
    num_days = predictions.shape[1]
    norm = Normalize(vmin=-0.6, vmax=1.25)

    fig = plt.figure(figsize=(14, 3 * num_days))
    gs = gridspec.GridSpec(num_days, 3, width_ratios=[1, 1, 0.05])

    date = start_date
    for row in range(num_days):
        # Truth
        ax = fig.add_subplot(gs[row, 0])
        ax.contourf(longitude, latitude, targets[row], cmap='RdBu_r', norm=norm)
        ax.set_title(f'Truth {date.date()}')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        # Prediction
        ax = fig.add_subplot(gs[row, 1])
        cf = ax.contourf(longitude, latitude, predictions[0, row, 0, :, :],
                         cmap='RdBu_r', norm=norm)
        ax.set_title(f'Prediction {date.date()}')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')

        date += timedelta(days=1)

    cbar_ax = fig.add_subplot(gs[:, 2])
    fig.colorbar(cf, cax=cbar_ax, label='SLA (m)')
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def plot_error(predictions, targets, latitude, longitude, start_date, output_file):
    """Plot prediction errors (Truth - Prediction)."""
    num_days = predictions.shape[1]
    norm = Normalize(vmin=-0.5, vmax=0.5)

    fig = plt.figure(figsize=(10, 2.5 * num_days))
    gs = gridspec.GridSpec(num_days, 1)

    date = start_date
    for row in range(num_days):
        error = targets[row] - predictions[0, row, 0, :, :]
        ax = fig.add_subplot(gs[row, 0])
        cf = ax.contourf(longitude, latitude, error, cmap='RdBu_r', norm=norm)
        ax.set_title(f'Error {date.date()} (Truth - Pred)')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        date += timedelta(days=1)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(cf, cax=cbar_ax, label='Error (m)')
    plt.subplots_adjust(hspace=0.4)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def plot_rmse(rmse_values, output_file):
    """Plot RMSE curve over prediction days."""
    days = range(1, len(rmse_values) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(days, rmse_values, 'o-', linewidth=2, markersize=8, color='#2196F3')
    plt.fill_between(days, rmse_values, alpha=0.3, color='#2196F3')
    plt.xlabel('Prediction Day')
    plt.ylabel('RMSE (meters)')
    plt.title('Prediction Error Over Time')
    plt.grid(True, alpha=0.3)
    plt.xticks(days)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate SLA predictions against ground truth',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python evaluate.py --input sla_1112_1118.nc --target sla_1119_1125.nc --start-date 2024-11-19
        """
    )
    parser.add_argument('--input', type=str, required=True,
                        help='Input NetCDF file (7 days for prediction)')
    parser.add_argument('--target', type=str, required=True,
                        help='Target NetCDF file (ground truth)')
    parser.add_argument('--start-date', type=str, required=True,
                        help='Start date of predictions (YYYY-MM-DD)')
    parser.add_argument('--model', type=str, default='best_model.pth',
                        help='Model weights file')
    parser.add_argument('--output-dir', type=str, default='evaluation',
                        help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    start_date = datetime.strptime(args.start_date, '%Y-%m-%d')

    # Load model
    print(f"Loading model: {args.model}")
    model = ConvLSTM(**MODEL_CONFIG).to(device)
    model.load_state_dict(torch.load(args.model, weights_only=False))
    model.eval()

    # Load data
    print(f"Loading input: {args.input}")
    input_data, latitude, longitude = load_nc_data(args.input)

    print(f"Loading target: {args.target}")
    targets, _, _ = load_nc_data(args.target)

    num_days = len(targets)
    print(f"Evaluating {num_days} days...")

    # Predict
    predictions = predict_days(model, input_data[:7], num_days=num_days)

    # Calculate RMSE
    rmse_values = calculate_rmse(predictions, targets)

    print("\n" + "=" * 40)
    print("RMSE Results")
    print("=" * 40)
    for i, rmse in enumerate(rmse_values):
        print(f"  Day {i+1}: {rmse:.4f} m")
    print("-" * 40)
    print(f"  Average: {np.mean(rmse_values):.4f} m")
    print("=" * 40)

    # Save plots
    plot_comparison(predictions, targets, latitude, longitude, start_date,
                    os.path.join(args.output_dir, 'comparison.png'))
    print(f"\nSaved: {args.output_dir}/comparison.png")

    plot_error(predictions, targets, latitude, longitude, start_date,
               os.path.join(args.output_dir, 'error.png'))
    print(f"Saved: {args.output_dir}/error.png")

    plot_rmse(rmse_values, os.path.join(args.output_dir, 'rmse.png'))
    print(f"Saved: {args.output_dir}/rmse.png")

    print("\nDone!")


if __name__ == '__main__':
    main()
