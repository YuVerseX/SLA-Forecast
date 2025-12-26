"""
Predict future SLA using trained ConvLSTM model.

Usage:
    python predict.py --input INPUT.nc --start-date YYYY-MM-DD

Examples:
    python predict.py --input sla_1112_1118.nc --start-date 2024-11-19
    python predict.py --input data.nc --start-date 2024-11-19 --days 14

Arguments:
    --input       Input NetCDF file (must contain at least 7 days of SLA data)
    --start-date  First day to predict (format: YYYY-MM-DD)
    --days        Number of days to predict (default: 7)
    --model       Model weights file (default: best_model.pth)
    --output      Output filename prefix (optional)
"""
import argparse
from datetime import datetime, timedelta

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import gridspec
import numpy as np
import torch

from model import ConvLSTM
from utils import load_nc_data, MODEL_CONFIG
import netCDF4 as nc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_days(model, input_data, num_days=7):
    """
    Predict SLA for multiple days using autoregressive approach.

    The model predicts one day at a time, then uses its own prediction
    as input for the next day.

    Args:
        model: Trained ConvLSTM model
        input_data: Initial 7-day SLA data, shape (7, lat, lon)
        num_days: Number of days to predict

    Returns:
        predictions: shape (num_days, lat, lon)
    """
    input_data = np.nan_to_num(input_data)
    # Shape: (1, 7, 1, lat, lon)
    inputs = torch.Tensor(input_data[np.newaxis, :, np.newaxis, ...]).to(device)

    predictions = []
    for day in range(num_days):
        with torch.no_grad():
            pred = model(inputs)  # (1, 1, 1, lat, lon)
        predictions.append(pred.cpu().numpy())
        # Slide window: drop oldest day, append new prediction
        inputs = torch.cat([inputs[:, 1:], pred], dim=1)

    result = np.concatenate(predictions, axis=1)
    return np.squeeze(result, axis=(0, 2))  # (num_days, lat, lon)


def save_plot(predictions, latitude, longitude, start_date, output_file):
    """Save prediction visualization as PNG."""
    vmin, vmax = -0.6, 1.25
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(10, 2.5 * len(predictions)))
    gs = gridspec.GridSpec(len(predictions), 1)

    date = start_date
    for i, pred in enumerate(predictions):
        ax = fig.add_subplot(gs[i, 0])
        cf = ax.contourf(longitude, latitude, pred, cmap='RdBu_r', norm=norm)
        ax.set_title(f'SLA Prediction {date.date()}')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        date += timedelta(days=1)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(cf, cax=cbar_ax)
    plt.subplots_adjust(hspace=0.5)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()


def save_netcdf(predictions, latitude, longitude, start_date, output_file):
    """Save predictions to NetCDF file."""
    with nc.Dataset(output_file, 'w', format='NETCDF4') as ds:
        ds.createDimension('time', None)
        ds.createDimension('latitude', len(latitude))
        ds.createDimension('longitude', len(longitude))

        times = ds.createVariable('time', 'f8', ('time',))
        lat = ds.createVariable('latitude', 'f8', ('latitude',))
        lon = ds.createVariable('longitude', 'f8', ('longitude',))
        sla = ds.createVariable('sla', 'f4', ('time', 'latitude', 'longitude'))

        times.units = 'days since 1970-01-01'
        lat.units = 'degrees_north'
        lon.units = 'degrees_east'
        sla.units = 'meters'
        sla.long_name = 'Sea Level Anomaly (Predicted)'

        ref_date = datetime(1970, 1, 1)
        time_values = [(start_date + timedelta(days=i) - ref_date).days
                       for i in range(len(predictions))]

        times[:] = time_values
        lat[:] = latitude
        lon[:] = longitude
        sla[:] = predictions


def main():
    parser = argparse.ArgumentParser(
        description='Predict SLA using trained ConvLSTM model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py --input sla_1112_1118.nc --start-date 2024-11-19
  python predict.py --input data.nc --start-date 2024-11-19 --days 14
        """
    )
    parser.add_argument('--input', type=str, required=True,
                        help='Input NetCDF file (7+ days of SLA data)')
    parser.add_argument('--start-date', type=str, required=True,
                        help='Start date for predictions (YYYY-MM-DD)')
    parser.add_argument('--days', type=int, default=7,
                        help='Number of days to predict (default: 7)')
    parser.add_argument('--model', type=str, default='best_model.pth',
                        help='Model weights file (default: best_model.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output filename prefix')
    args = parser.parse_args()

    start_date = datetime.strptime(args.start_date, '%Y-%m-%d')

    # Output filename
    if args.output:
        prefix = args.output
    else:
        end_date = start_date + timedelta(days=args.days - 1)
        prefix = f"SLA_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}"

    # Load model
    print(f"Loading model: {args.model}")
    model = ConvLSTM(**MODEL_CONFIG).to(device)
    model.load_state_dict(torch.load(args.model, weights_only=False))
    model.eval()

    # Load data
    print(f"Loading input: {args.input}")
    sla_data, latitude, longitude = load_nc_data(args.input)
    print(f"  Shape: {sla_data.shape}")

    if len(sla_data) < 7:
        print(f"Error: Need at least 7 days of data, got {len(sla_data)}")
        return

    # Predict
    print(f"Predicting {args.days} days from {args.start_date}...")
    predictions = predict_days(model, sla_data[:7], num_days=args.days)

    # Save
    save_plot(predictions, latitude, longitude, start_date, f"{prefix}.png")
    print(f"  Saved: {prefix}.png")

    save_netcdf(predictions, latitude, longitude, start_date, f"{prefix}.nc")
    print(f"  Saved: {prefix}.nc")

    print("Done!")


if __name__ == '__main__':
    main()
