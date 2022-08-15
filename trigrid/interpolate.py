"""
This module drafts how to chunk and parallelize interpolation of large regularly gridded
data on arbitrary points.
"""

import sys

import numpy as np
from dask import delayed
from scipy.interpolate import LinearNDInterpolator
import dask
import xarray as xr


def chunk_data_overlap(da, ci, cj):
    """
    Make overlapping chunks
    ci, cj: Chunk sizes in x/y direction
    """
    i = 0
    I, J = len(da.lon), len(da.lat)
    while i < I:
        i_lo = max(i-1, 0)
        i_hi = min(i+ci+1, I)
        i += ci
        j = 0
        while j < J:
            j_lo = max(j-1, 0)
            j_hi = min(j+cj+1, J)
            j += cj
            yield da.isel(lon=slice(i_lo, i_hi), lat=slice(j_lo, j_hi))

def array_coords_overlap(coords1, coords2):
    """
    Check whether two sets of coordinates overlap (box-wise).

    Parameters
    ----------
    coords1, coords2 : tuples of arrays
    """
    for coord1, coord2 in zip(coords1, coords2):
        if (
            coord1.min() > coord2.max()
            or coord1.max() < coord2.min()
        ):
            return False
    return True

@delayed
def interpolate(da, x_target, y_target):
    if array_coords_overlap((da.lon.values, da.lat.values), (x_target, y_target)):
        x, y = np.meshgrid(da.lon, da.lat)
        points = np.stack([x.flatten(), y.flatten()]).T
        values = da.values.flatten()
        interpolator = LinearNDInterpolator(points, values)
        return interpolator(x_target, y_target)
    else:
        return np.nan * np.zeros_like(x_target)

def _load_data():
    source='/home/resources/EMODNET_2020/*.nc'
    lon0, lon1, lat0, lat1 = 4, 5, 60, 60.5

    def _crop(ds):
        """
        EMODNET tiles overlap by two cells on each boundary.
        """
        return ds.isel(lon=slice(2, -1), lat=slice(2, -1))

    with dask.config.set(**{'array.slicing.split_large_chunks': False}):
        with xr.open_mfdataset(source, preprocess=_crop) as ds:
            return -ds.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))['elevation']

if __name__ == "__main__":
    da = _load_data()

    x_target = np.array([4.3, 4.4])
    y_target = np.array([60.2, 60.25])

    chunk_it = chunk_data_overlap(da, 100, 100)
    chunks = list(delayed(c) for c in chunk_it)

    interpolated_from_chunk = []
    for c in chunks:
        interpolated_from_chunk.append(interpolate(c, x_target, y_target))

    topo_delayed = delayed(np.nanmean)(delayed(np.stack)(interpolated_from_chunk), axis=0)
    topo = topo_delayed.compute()
