"""
Shared utilities for SLA-Forecast project.
"""
import netCDF4 as nc

# Model configuration (shared across all scripts)
MODEL_CONFIG = {
    'input_dim': 1,
    'hidden_dim': [64, 64, 64],
    'output_dim': 1,
    'kernel_size': (3, 3),
}


def load_nc_data(filepath):
    """
    Load SLA data from NetCDF file.

    Args:
        filepath: Path to NetCDF file

    Returns:
        sla: Sea level anomaly data (time, lat, lon)
        latitude: Latitude coordinates
        longitude: Longitude coordinates
    """
    with nc.Dataset(filepath, 'r') as dataset:
        sla = dataset.variables['sla'][:]
        latitude = dataset.variables['latitude'][:]
        longitude = dataset.variables['longitude'][:]
    return sla, latitude, longitude
