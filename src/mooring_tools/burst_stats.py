""" burst_stats.py

"""
import numpy as np
import pandas as pd
import xarray as xr

def make_scalar_df(ds: xr.Dataset) -> pd.DataFrame:
    """ Get the scalar variables from a Dataset and 
    create to a Data Frame containing only scalar variables 
    from the Dataset. 

    Parameters
    ----------
    ds: xr.Dataset
    
    Returns
    -------
    pd.DataFrame
        Data Frame with columns as all scalar numeric
        variables from the Dataset and a datetime index.
    """
    scalar_vars = [v for v in ds.data_vars if ds[v].dims == ('time',) and np.issubdtype(ds[v].dtype, np.number)]
    
    # Next, convert the scalar variables to a data frame (this is done bc the built in xarray groupby function is a loop that fallsback to pandas but is much slower on the roundtripping data sets)
    ds_df = ds[scalar_vars].to_dataframe()
    return ds_df


def resample_burst_stats(df: pd.DataFrame, freq: str='900s') -> pd.DataFrame:
    """This is a description that isn't too long.

    This is why we are using the function. The function groups data,
    evaluates statistics, and compiles the stats into a table.
    How do we know that this is a Pandas docstring?
        includes "Parameters" and "Returns" below

    Parameters
    ----------
    df: pd.DataFrame
        this is what should be in the data frame - numeric type and datetime index
    freq: str, default = '900s'
        groups data on this frequency w/ default 15 min burst duration unless other 
        time basis is specified.

    Returns
    -------
    pd.DataFrame
        DataFrame with median and median absolute deviation
    """
    resampler = df.resample(freq, origin='start_day', offset=pd.Timedelta('3150s'))
    median = resampler.median()
    
    # Now calculate the median absolute deviation
    group_median = resampler.transform('median')
    deviations = (df - group_median).abs()
    mad = deviations.resample(freq, origin='start_day', offset=pd.Timedelta('3150s')).median()
    
    stats = pd.concat([median, mad], axis=1, keys=['median', 'mad']).swaplevel(axis=1).sort_index(axis=1)
    # Adjust back to the start of the sample period
    stats.index = stats.index + pd.Timedelta('450s')  
    return stats


def fill_harmonic_gaps(series: pd.Series, periods: tuple[str, str]=("365.25D", "182.625D")) -> tuple[pd.Series, pd.Series]:
    """Fill gaps in a time-indexed Series with a trend + harmonic fit.

    Model: y(t) = a0 + a1*t + A1*cos(w1*t) + B1*sin(w1*t) + A2*cos(w2*t) + B2*sin(w2*t)
    This is linear in its coefficients, so it is fit with ordinary least
    squares on the non-gap points, then evaluated everywhere to fill the gaps.

    Parameters
    ----------
    series : pandas.Series
        Time-indexed values, with NaNs marking gaps to fill.
    periods : tuple[str, ...], default ("365.25D", "182.625D")
        Harmonic periods to fit. Defaults are annual and semiannual cycles.

    Returns
    -------
    filled : pandas.Series
        The input series with the gaps replaced by the fitted values.
    fitted : pandas.Series
        The fitted model evaluated at every time in the input.
    """
    t = (series.index - series.index[0]) / pd.Timedelta('1s')
    omegas = [2 * np.pi / (pd.Timedelta(p) / pd.Timedelta('1s')) for p in periods]

    X = np.column_stack([
        np.ones_like(t),
        t,
        *[f(omega * t) for omega in omegas for f in (np.cos, np.sin)],
    ])

    valid = series.notna().values
    coeffs, *_ = np.linalg.lstsq(X[valid], series.values[valid], rcond=None)

    fitted = pd.Series(X @ coeffs, index=series.index)
    filled = series.where(valid, fitted)
    return filled, fitted