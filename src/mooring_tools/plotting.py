""" plotting.py
"""
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np

def plot_raw_timeseries(ctd: xr.Dataset, do: xr.Dataset, t1: np.datetime64=None, t2: np.datetime64=None):
    """Zoom in a week's worth of data
    """
    # First plot the temperature and salinity from the CTD data set.
    fig, (ax, axb) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

    ax.plot(ctd['time'].sel(time=slice(t1, t2)), ctd['sea_water_temperature'].sel(time=slice(t1, t2)), color='tab:red', linestyle='', marker= '.', label='Temperature (°C)')
    ax.set_ylabel('Temperature (°C)', color='tab:red')
    ax.set_title('Irminger Sea Temperature and Salinity at 12m Depth')

    ax2 = ax.twinx()
    ax2.plot(ctd['time'].sel(time=slice(t1, t2)), ctd['sea_water_practical_salinity'].sel(time=slice(t1, t2)), color='tab:blue', linestyle='', marker='.', label='Salinity (PSU)')
    ax2.set_ylabel('Salinity (PSU)', color='tab:blue')

    ax.grid()
    ax2.grid()

    axb.plot(do['time'].sel(time=slice(t1, t2)), do['oxygen_concentration_corrected'].sel(time=slice(t1, t2)), color='tab:green', linestyle='', marker='.', label='Oxygen (µmol/kg)')
    axb.set_ylabel('Oxygen (µmol/kg)', color='tab:green')
    axb.grid()

    fig.autofmt_xdate()
    return fig