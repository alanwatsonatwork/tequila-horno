"""
The :mod:`horno.image` module contains utility routines for manipulating and showing images.
"""

import warnings

import numpy as np

import astropy.stats
import astropy.visualization

import photutils.aperture

import scipy.ndimage

import matplotlib.pyplot as plt


def sigmaclippedstats(data, sigma=3.0, axis=None):
    """
    Return sigma-clipped statistics of the given data.

    This behaves exactly as::

        astropy.stats.sigma_clipped_stats(
            data, sigma=sigma, axis=axis, cenfunc="median", stdfunc="mad_std"
        )

    except that it converts all ndarrays to float32 before returning them and ignores warnings (typically about NaNs).

    Furthermore, for the common case of clipping a stack of 2D arrays, it does
    so row by row, which is much more efficient in terms of memory use.

    :param data: The data of which to calculate the statistics.
    :param sigma: The number of standard deviations for the upper and lower
        clipping limits. Defaults to 3.0
    :param axis: The axis along with to calculate the statistics. Defaults to None.
    :return: The mean, median, and standard deviation of the data after clipping.
    """

    if not isinstance(data, np.ndarray):
        data = np.array(data)

    with warnings.catch_warnings():

        warnings.simplefilter("ignore", Warning)

        if axis == 0 and len(data.shape) == 3:

            ny = data.shape[1]
            nx = data.shape[2]

            meanimage = np.full([ny, nx], np.nan, dtype="float32")
            medianimage = np.full([ny, nx], np.nan, dtype="float32")
            sigmaimage = np.full([ny, nx], np.nan, dtype="float32")

            for iy in range(ny):
                meanrow, medianrow, sigmarow = astropy.stats.sigma_clipped_stats(
                    data[:, iy, :],
                    sigma=sigma,
                    axis=0,
                    cenfunc="median",
                    stdfunc="mad_std",
                )

                meanimage[iy, :] = meanrow
                medianimage[iy, :] = medianrow
                sigmaimage[iy, :] = sigmarow

            mean = meanimage
            median = medianimage
            sigma = sigmaimage

        else:

            mean, median, sigma = astropy.stats.sigma_clipped_stats(
                data, sigma=sigma, axis=axis, cenfunc="median", stdfunc="mad_std"
            )

    if isinstance(mean, np.ndarray):
        mean = mean.astype("float32")
    if isinstance(median, np.ndarray):
        median = median.astype("float32")
    if isinstance(sigma, np.ndarray):
        sigma = sigma.astype("float32")

    return mean, median, sigma


def clippedmean(data, sigma=3.0, axis=None):
    """
    Return the sigma-clipped mean of the given data.

    This behaves exactly as::

        mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
        return mean

    :param data: The data of which to calculate the statistics.
    :param sigma: The number of standard deviations for the upper and lower
            clipping limits. Defaults to 3.0
    :param axis: The axis along with to calculate the mean. Defaults to None.
    :return: The mean of the data after clipping.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
    return mean


def clippedsigma(data, sigma=3.0, axis=None):
    """
    Return the sigma-clipped standard deviation of the given data.

    This behaves exactly as::

        mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
        return sigma

    :param data: The data of which to calculate the statistics.
    :param sigma: The number of standard deviations for the upper and lower
            clipping limits. Defaults to 3.0
    :param axis: The axis along with to calculate the standard deviation. Defaults to None.
    :return: The standard deviation of the data after clipping.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
    return sigma


def clippedmeanandsigma(data, sigma=3.0, axis=None):
    """
    Return the sigma-clipped mean and standard deviation of the given data.

    This behaves exactly as::

        mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
        return mean, sigma

    :param data: The data of which to calculate the statistics.
    :param sigma: The number of standard deviations for the upper and lower
            clipping limits. Defaults to 3.0
    :param axis: The axis along with to calculate the mean and standard deviation. Defaults to None.
    :return: The mean and standard deviation of the data after clipping.
    """
    mean, median, sigma = sigmaclippedstats(data, sigma=sigma, axis=axis)
    return mean, sigma


def mean(data, axis=None):
    """
    Return the mean of the given data.

    This behaves exactly as::

        np.nanmean(data, axis=axis)

    except that it ignores warnings (typically about all NaNs).

    :param data: The data of which to calculate the statistics.
    :param axis: The axis along with to calculated the mean. Defaults to None.
    :return: The mean of the data.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        return np.nanmean(data, axis=axis)


def median(data, axis=None):
    """
    Return the median of the given data.

    This behaves exactly as::

        np.nanmedian(data, axis=axis)

    except that it ignores warnings (typically about all NaNs).

    :param data: The data of which to calculate the statistics.
    :param axis: The axis along with to calculated the median. Defaults to None.
    :return: The median of the data.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)
        return np.nanmedian(data, axis=axis)


def medianfilter(data, size):
    """
    Return a median-filtered copy of the given data.

    This behaves exactly as::

        scipy.ndimage.median_filter(data, size)

    Each value in each pixel of the returned array is the median in a neightborhood centered on the corresponding pixel in the input array whose size is given by the size parameter. NaNs in the input array are not ignored, so the presence of a NaN in the neighborhood will cause the value of the output pixel to be NaN.

    :param data: The data to be filtered.
    :param size: The size of the fitlering kernel.
    :return: A median-filtered copy of the data.
    """
    return scipy.ndimage.median_filter(data, size)


def uniformfilter(data, size):
    """
    Return a uniform-filtered copy of the given data.

    This behaves exactly as::

        scipy.ndimage.median_filter(data, size)

    Each value in each pixel of the returned array is the mean in a neightborhood centered on the corresponding pixel in the input array whose size is given by the size parameter. NaNs in the input array are not ignored, so the presence of a NaN in the neighborhood will cause the value of the output pixel to be NaN.

    :param data: The data to be filtered.
    :param size: The size of the fitlering kernel.
    :return: A uniform-filtered copy of the data.
    """
    return scipy.ndimage.filters.uniform_filter(data, size=size, mode="nearest")


def show(
    data,
    zmin=None,
    zmax=None,
    zrange=False,
    zscale=False,
    contrast=0.25,
    small=False,
    aperturexy=None,
    apertureradius=[],
    aperturecolor="red",
    aperturealpha=1.0,
    secondaperturexy=None,
    secondapertureradius=[],
    secondaperturecolor="blue",
    secondaperturealpha=1.0,
    cmap="viridis",
    invertcmap=False,
    colorbar=True,
    path=None,
):
    """
    Display an image as a graphic and optionally write the graphic to a file.

    The z interval (the values corresponding to the extremes of the color map) is calculated as follows. If both zmin and zmax are not None, use their values for the z interval. Otherwise, if zrange is not False, use use the full range of the data. Otherwise, if zscale is not False, use the zcale algorithm. Otherwise, raise an error.

    :param data: A 2-d image.
    :param zmin: The minimum value of the z interval. Defaults to None.
    :param zmax: The maximum value of the z interval. Defaults to None.
    :param zrange: If True, the z interval corresponds to the full range of the data. Defaults to False.
    :param zscale: If True, the z interval is calculated ysing the zscale algoritm. Defaults to False.
    :param contrast: The contrast parameter for the zscale algorith. Defaults to 0.25.
    :param small: If True, display the image as small. Defaults to False.
    :param aperturexy: A list of positions of primary apertures that should be marked on the graphic. The positions are specified as (x,y) pairs. Defaults to None.
    :param apertureradius: A list of radii for the primary apertures. Defaults to [].
    :param aperturecolor: The color in which the primary apertures should be marked. Defaults to "red".
    :param aperturealpha: The opacity with which the primary apertures should be marked. Defaults to 1.0.
    :param secondaperturexy: A list of positions of secondary apertures that should be marked on the graphic. The positions are specified as (x,y) pairs. Defaults to None.
    :param secondapertureradius: A list of radii for the secondary apertures. Defaults to [].
    :param secondaperturecolor: The color in which the secondary apertures should be marked. Defaults to "blue".
    :param secondaperturealpha:  The opacity with which the secondary apertures should be marked. Defaults to 1.0.
    :param cmap: The color map, from the list of allowed matplotlib color maps. Defaults to "viridis".
    :param invertcmap: If True, then invert the color map. Defaults to False
    :param colorbar: If True, then draw a color bar. Defaults to True.
    :param path: If not None, then also write the graphic to the named file. Defaults to None.
    """

    if zmin is not None and zmax is not None:
        interval = astropy.visualization.ManualInterval(zmin, zmax)
    elif zrange:
        interval = astropy.visualization.MinMaxInterval()
    elif zscale:
        interval = astropy.visualization.ZScaleInterval(contrast=contrast)
    else:
        raise RuntimeError("the z interval is not specified.")
    stretch = astropy.visualization.LinearStretch()
    norm = astropy.visualization.ImageNormalize(
        data, interval=interval, stretch=stretch
    )

    ny = data.shape[0]
    nx = data.shape[1]

    if small:
        plt.figure(figsize=(5, 5 * ny / nx))
    else:
        plt.figure(figsize=(10, 10 * ny / nx))
    plt.imshow(data, origin="lower", norm=norm, cmap=cmap)

    # nmax = max(ny, nx)
    # if nmax > 1000:
    #    tickinterval = 100
    # else:
    #    tickinterval = int(math.pow(2, int(math.log2(nmax / 16))))
    # ticks = list(
    #    np.linspace(
    #        -tickinterval * (nmax // 2 // tickinterval),
    #        +tickinterval * (nmax // 2 // tickinterval),
    #        1 + 2 * (nmax // 2 // tickinterval),
    #    )
    # )
    # plt.xticks(ticks, rotation=90)
    # plt.yticks(ticks)
    fraction = 0.03
    pad = 0.02
    if colorbar:
        plt.colorbar(
            fraction=fraction,
            aspect=1 / fraction,
            pad=pad,
            shrink=1 / (1 + fraction + pad),
        )

    if aperturexy is not None:
        aperturexy = np.array(aperturexy)
        if isinstance(apertureradius, (int, float)):
            apertureradius = [apertureradius]
        for apertureradius in apertureradius:
            apertures = photutils.aperture.CircularAperture(
                aperturexy, r=apertureradius
            )
            apertures.plot(color=aperturecolor, lw=1.5, alpha=aperturealpha)

    if secondaperturexy is not None:
        secondaperturexy = np.array(secondaperturexy)
        if isinstance(secondapertureradius, (int, float)):
            secondapertureradius = [secondapertureradius]
        for secondapertureradius in secondapertureradius:
            secondapertures = photutils.aperture.CircularAperture(
                secondaperturexy, r=secondapertureradius
            )
            secondapertures.plot(
                color=secondaperturecolor, lw=1.5, alpha=secondaperturealpha
            )

    if path is not None:
        plt.savefig(path)

    plt.show()


############################################################################


def makesplit(data):
    """
    Return a spit image with (I,Q,U) planes.

    Unsplit Polarsens images contain superpixels with polarizing filters at 0, 45, 90, and 135 degrees. A split image has (I,Q,U) planes calculated from these.

    :param data: An unsplit image.

    :return: The corresponding split image.
    """

    # We have the choice to use the raw planes (00, 01, 10, and 11), the (I, Q,
    # U) planes, or the (I, q, u) planes. One advantage of (I, Q, U) and (I, q,
    # u) over the raw planes is that stars have the same centers in both. One
    # advantage of (I, q, u) over (I, Q, U) is that we can construct it in such
    # a way that errors are uncorrelated between q and u.

    data00 = data[0::2, 0::2]
    data01 = data[0::2, 1::2]
    data10 = data[1::2, 0::2]
    data11 = data[1::2, 1::2]

    # Use the nominal order 0, 45, 90, and 135 degrees.
    I = 0.5 * (data00 + data01 + data11 + data10)
    Q = data00 - data11
    U = data01 - data10

    return makedataIQU(I, Q, U)


def makedataIQU(dataI, dataQ, dataU):
    """
    Return a split image with (I,Q,U) planes.

    :param dataI: The I plane.
    :param dataQ: The Q plane.
    :param dataU: The U plane.
    :return: The split image with (I,Q,U) planes corresponding to the data parameters.
    """
    return np.array([dataI, dataQ, dataU])


def dataI(data):
    """
    Return the I plane of a split image.

    :param data: A split image.
    :return: The I plane of the given data image.
    """
    return data[0]


def dataQ(data):
    """
    Return the Q plane of a split image.

    :param data: A split image.
    :return: The Q plane of the given data image.
    """
    return data[1]


def dataU(data):
    """
    Return the U plane of a split image.

    :param data: A split image.
    :return: The U plane of the given data image.
    """
    return data[2]
