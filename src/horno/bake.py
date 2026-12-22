import errno
import math
import os
import os.path
import warnings

import numpy as np

import horno.fits
import horno.image
import horno.instrument
import horno.split
import horno.path
import horno.log

################################################################################

_detectortemperaturestep = 10


def setdetectortemperaturestep(detectortemperaturestep):
    global _detectortemperaturestep
    _detectortemperaturestep = detectortemperaturestep


def _mapdetectortemperature(detectortemperature):
    return _detectortemperaturestep * round(
        detectortemperature / _detectortemperaturestep
    )


################################################################################

_darkdata = {}
_flatdata = None


def _darkpath(exposuretime, detectortemperature, readmode, tag):
    exposuretime = round(exposuretime)
    detectortemperature = _mapdetectortemperature(detectortemperature)
    if tag is None:
        tagtext = ""
    else:
        tagtext = "-%s" % tag
    return horno.path.getdarkfitspath(
        "dark-%d@%+d@%s%s.fits"
        % (
            exposuretime,
            detectortemperature,
            readmode,
            tagtext,
        )
    )


def _flatpath(tag):
    if tag is None:
        tagtext = ""
    else:
        tagtext = "-%s" % tag
    return horno.path.getflatfitspath("flat%s.fits" % (tagtext))


def _setdarkdata(exposuretime, detectortemperature, readmode, data):
    exposuretime = round(exposuretime)
    detectortemperature = _mapdetectortemperature(detectortemperature)
    key = "%d@%+d@%s" % (exposuretime, detectortemperature, readmode)
    global _darkdata
    _darkdata[key] = data


def _getdarkdata(exposuretime, detectortemperature, readmode):
    exposuretime = round(exposuretime)
    detectortemperature = _mapdetectortemperature(detectortemperature)
    key = "%d@%+d@%s" % (exposuretime, detectortemperature, readmode)
    if key not in _darkdata:
        raise RuntimeError("no dark is available.")
    else:
        return _darkdata[key]


def _setflatdata(data):
    global _flatdata
    _flatdata = data


def _getflatdata():
    if _flatdata is None:
        raise RuntimeError("no flat is available.")
    return _flatdata


################################################################################


def readdark(
    exposuretime,
    detectortemperature,
    readmode,
    tag=None,
    name="readdark",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Read and return a dark image with the specified exposure time, detector
    temperature, read mode, and tag.

    The dark image is read from the directory specified by
    ``horno.path.setdarkfitsdirectory`` and is stored in the global dark image
    bank for use in reductions.

    :param exposuretime: The exposure time of the dark image, in seconds.
    :param detectortemperature: The detector temperature of the dark image, in
        degrees Celsius.
    :param readmode: The read mode of the dark image, as a string.
    :param tag: An optional tag identifying the dark image. Defaults to
        ``None``.

    :param name: Standard logger parameter. Defaults to ``"readdark"``.
    :param logger: Standard logger parameter. Defaults to ``None``.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :raises FileNotFoundError: If no dark file matches the supplied parameters.

    :return: The unsplit data array corresponding to the dark image.
    """

    logger = horno.log.getlogger(logger)

    if tag is None:
        tagtext = ""
    else:
        tagtext = ' (with tag "%s")' % tag

    path = _darkpath(exposuretime, detectortemperature, readmode, tag)
    if not os.path.exists(path):
        if verbose or not silent:
            logger(
                name,
                "unable to read %.0f second dark for %+.0f C and readmode %s%s."
                % (exposuretime, detectortemperature, readmode, tagtext),
            )
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if verbose or not silent:
        logger(
            name,
            "reading %.0f second dark for %+.0f C and readmode %s%s."
            % (exposuretime, detectortemperature, readmode, tagtext),
        )
    if verbose:
        logger(name, "reading %s." % (os.path.basename(path)))
    data = horno.fits.readproductdata(
        path,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )
    _setdarkdata(exposuretime, detectortemperature, readmode, data)
    return data


def readflat(
    tag=None,
    name="readflat",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Read and return a flat image with the specified tag.

    The flat image is read from the directory specified by
    ``horno.path.setflatfitsdirectory`` and is stored in the global flat image
    bank for use in reductions.

    :param tag: An optional tag identifying the flat image. Defaults to
        ``None``.

    :param name: Standard logger parameter. Defaults to ``"readflat"``.
    :param logger: Standard logger parameter. Defaults to ``None``.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :raises FileNotFoundError: If no flat file matches the supplied parameters.

    :return: The unsplit data array corresponding to the flat image.
    """
    logger = horno.log.getlogger(logger)

    if tag is None:
        tagtext = ""
    else:
        tagtext = ' (with tag "%s")' % tag

    path = _flatpath(tag)
    if not os.path.exists(path):
        if verbose or not silent:
            logger(name, "unable to read flat%s." % (tagtext))
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if verbose or not silent:
        logger(name, "reading flat%s." % (tagtext))
    if verbose:
        logger(name, "reading %s." % (os.path.basename(path)))
    data = horno.fits.readproductdata(
        path,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )
    _setflatdata(data)
    return data


def writedark(
    exposuretime,
    detectortemperature,
    readmode,
    tag=None,
    name="writedark",
    logger=None,
    silent=False,
    verbose=False,
):
    logger = horno.log.getlogger(logger)
    path = _darkpath(exposuretime, detectortemperature, readmode, tag)
    data = _getdarkdata(exposuretime, detectortemperature, readmode)
    if verbose or not silent:
        logger(name, "writing %s." % (os.path.basename(path)))
    horno.fits.writeproduct(
        path,
        data,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )
    return


def writeflat(
    tag=None,
    name="writeflat",
    logger=None,
    silent=False,
    verbose=False,
):
    logger = horno.log.getlogger(logger)
    path = _flatpath(tag)
    data = _getflatdata()
    if verbose or not silent:
        logger(name, "writing %s." % (os.path.basename(path)))
    horno.fits.writeproduct(
        path,
        data,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )
    return


################################################################################


def usefakedark(
    exposuretime,
    detectortemperature,
    readmode,
    name="usefakedark",
    logger=None,
    silent=False,
    verbose=False,
):
    logger = horno.log.getlogger(logger)
    if verbose or not silent:
        logger(name, "using fake dark.")
    data = 0
    _setdarkdata(exposuretime, detectortemperature, readmode, data)
    return data


def usefakeflat(
    name="usefakeflat",
    logger=None,
    silent=False,
    verbose=False,
):
    logger = horno.log.getlogger(logger)
    if verbose or not silent:
        logger(name, "using fake flat.")
    data = 1
    _setflatdata(data)
    return data


################################################################################


def bake(
    fitspath,
    name="bake",
    dooffset=False,
    dotrim=False,
    dodark=False,
    doflat=False,
    dosky=False,
    dowindow=False,
    dosplit=False,
    dorotate=False,
    nwindow=None,
    nmargin=0,
    demosaicingalgorithm="independent-2x2",
    logger=None,
    silent=False,
    verbose=False,
):

    logger = horno.log.getlogger(logger)

    if verbose:
        logger(name, "reading %s." % (os.path.basename(fitspath)))
    header, data = horno.fits.readraw(
        fitspath, name=name, logger=logger, silent=silent, verbose=verbose
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Warning)

        # Set invalid pixels to nan.
        data[np.where(data == horno.instrument.datamax(header))] = np.nan
        data[np.where(data == horno.instrument.datamin(header))] = np.nan

        if (
            dooffset
            and horno.instrument.offsetyslice(header) is not None
            and horno.instrument.offsetxslice(header) is not None
        ):
            if verbose:
                logger(name, "removing offset.")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                offset = np.nanmedian(
                    data[
                        horno.instrument.offsetyslice(header),
                        horno.instrument.offsetxslice(header),
                    ]
                )
            if math.isnan(offset):
                raise RuntimeError("image offset is NaN.")
            if verbose:
                logger(name, "offset is %.2f." % offset)
            data -= offset

        if (
            dotrim
            and horno.instrument.trimyslice(header) is not None
            and horno.instrument.trimxslice(header) is not None
        ):
            if verbose:
                logger(name, "trimming.")
            data = data[
                horno.instrument.trimyslice(header), horno.instrument.trimxslice(header)
            ]

        if dodark:
            if verbose:
                logger(
                    name,
                    "subtracting dark for %.0f seconds at %+.0f C."
                    % (
                        round(horno.instrument.exposuretime(header)),
                        round(horno.instrument.detectortemperature(header)),
                    ),
                )
            data -= _getdarkdata(
                horno.instrument.exposuretime(header),
                horno.instrument.detectortemperature(header),
                horno.instrument.readmode(header),
            )

        if doflat:
            if verbose:
                logger(name, "dividing by flat.")
            data /= _flatdata

        if dosky:
            median = np.nanmedian(data)
            if verbose:
                logger(name, "subtracting median sky of %.1f DN." % (median))
            # data -= np.nanmedian(data, axis=0, keepdims=True)
            # data -= np.nanmedian(data, axis=1, keepdims=True)
            data -= np.nanmedian(data, keepdims=True)

        if nwindow is not None:

            if verbose:
                logger(name, "windowing to %d by %d." % (nwindow, nwindow))

            assert nwindow <= data.shape[0]
            assert nwindow <= data.shape[1]
            ylo = int((data.shape[0] - nwindow) / 2)
            yhi = ylo + nwindow
            xlo = int((data.shape[1] - nwindow) / 2)
            xhi = xlo + nwindow
            data = data[ylo:yhi, xlo:xhi].copy()

        if dosplit:
            if verbose:
                logger(name, "splitting.")
            gain = horno.instrument.gain(header)
            readnoise = horno.instrument.readnoise(header)
            datavariance = (np.maximum(data * gain, 0) + readnoise**2) / (gain**2)
            data = horno.split.split(
                data, datavariance, demosaicingalgorithm=demosaicingalgorithm
            )

            if dorotate:
                if verbose:
                    logger(name, "rotating to standard orientation.")
                data = horno.split.rotate(data, horno.instrument.rotation(header))

    return header, data


def makedark(
    fitspaths,
    exposuretime,
    detectortemperature,
    readmode,
    mindetectortemperature=None,
    maxdetectortemperature=None,
    fitspathsslice=None,
    tag=None,
    show=True,
    name="makedark",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Make and return a dark image with the specified exposure time, detector
    temperature, read mode, and tag.

    The dark image is stored in the global dark image bank for use in reductions
    and written to the directory specified by
    ``horno.path.setdarkfitsdirectory`` from which it can be subsequently read
    by ``horno.bake.readdark``.

    :param fitspaths:
        A pattern or list of patterns to be expanded by :func:`glob.glob`
        relative to the directory set by :func:`horno.path.setrawfitsdirectory`.
        The expansion must give a list of names of FITS files or compressed FITS
        files.

    :param exposuretime:
        A number or ``None``. If it is not ``None``, then files whose exposure
        time is not equal to the value are eliminated from the expanded list.

    :param detectortemperature:
        A number or ``None``. If it is not ``None``, then files whose rounded
        detector temperature is not equal to the value are eliminated from the
        expanded list.

    :param mindetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is less than the value are eliminated from the expanded
        list.

    :param maxdetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is greater than the value are eliminated from the expanded
        list.

    :param readmode:
        A read mode as a string or ``None``. If it is not ``None``, then files
        whose read mode is not equal to the value are eliminated from the
        expanded list.

    :param fitspathsslice:
        A slice, either of the string ``"firsthalf"`` or ``"secondhalf"``, or
        ``None``. If it is not ``None``, then the expanded and filtered list is
        sliced before being returned. The special values ``"firsthalf"`` or
        ``"secondhalf"`` refer, as might be expected, to slices containing the
        first half and second half of the file names.

    :param tag: An optional tag identifying the dark image. Defaults to
        ``None``.

    :param show: Show the dark image using ``horno.image.show``. Defaults to
        ``True``.

    :param name: Standard logger parameter. Defaults to "makedark".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :raises FileNotFoundError: If no dark files match the supplied parameters.
    :raises RuntimeError: If no dark files are accepted.

    :return: The unsplit data array corresponding to the dark image.
    """

    exposuretime = round(exposuretime)
    detectortemperature = round(detectortemperature)

    logger = horno.log.getlogger(logger)

    if tag is None:
        tagtext = ""
    else:
        tagtext = ' (with tag "%s")' % tag

    if verbose or not silent:
        logger(
            name,
            "making %.0f second dark for %+.0f C and readmode %s%s from %s."
            % (exposuretime, detectortemperature, readmode, tagtext, fitspaths),
        )

    fitspathlist = horno.path.getrawfitspaths(
        fitspaths,
        exposuretime=exposuretime,
        readmode=readmode,
        detectortemperature=detectortemperature,
        mindetectortemperature=mindetectortemperature,
        maxdetectortemperature=maxdetectortemperature,
        fitspathsslice=fitspathsslice,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )

    if len(fitspathlist) == 0:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), fitspath)
        return

    if verbose or not silent:
        logger(name, "%d dark files found." % len(fitspathlist))

    headerlist = []
    datalist = []
    for fitspath in fitspathlist:
        fitsbasename = os.path.basename(fitspath)
        header = horno.fits.readrawheader(
            fitspath, name="makedark", logger=logger, silent=silent, verbose=verbose
        )
        # Reject darks taken in daylight, civil twilight, or evening nautical
        # twilight, as these have noticeable light leaks.
        startskystate = header["SSNSK"]
        endskystate = header["ESNSK"]
        startsunha = float(header["SSNHA"])
        if startskystate == "daylight" or endskystate == "daylight":
            if verbose:
                logger(name, "rejecting %s: taken in daylight." % fitsbasename)
            continue
        if startskystate == "civiltwilight" or endskystate == "civiltwilight":
            if verbose:
                logger(
                    name,
                    "rejecting %s: taken in civil twilight." % fitsbasename,
                )
            continue
        if (
            startskystate == "nauticaltwilight" or endskystate == "nauticaltwilight"
        ) and startsunha > 0:
            if verbose:
                logger(
                    name,
                    "rejecting %s: taken in evening nautical twilight." % fitsbasename,
                )
            continue
        try:
            header, data = bake(
                fitspath,
                dooffset=True,
                dotrim=True,
                name="makedark",
                logger=logger,
                silent=silent,
                verbose=verbose,
            )
        except RuntimeError as e:
            if verbose:
                logger(name, "rejecting %s: %s" % (fitsbasename, e))
            continue
        if verbose:
            logger(
                name,
                "accepting %s." % fitsbasename,
            )
        headerlist.append(header)
        datalist.append(data)

    if len(datalist) == 0:
        raise RuntimeError("no files accepted.")

    if verbose or not silent:
        logger(name, "averaging %d darks with rejection." % len(datalist))
    datamean, datasigma = horno.image.clippedmeanandsigma(datalist, sigma=3, axis=0)

    mean, sigma = horno.image.clippedmeanandsigma(datamean, sigma=5)
    if verbose or not silent:
        logger(name, "mean in dark is %.2f DN." % (mean))
        logger(name, "spatial standard deviation in dark is %.2f DN." % (sigma))

    sigma = horno.image.clippedmean(datasigma, sigma=5) / math.sqrt(len(datalist))
    if verbose or not silent:
        logger(name, "estimated noise in dark is %.2f DN." % sigma)

    if show:
        horno.image.show(datamean, zscale=True)

    _setdarkdata(exposuretime, detectortemperature, readmode, datamean)
    writedark(
        exposuretime,
        detectortemperature,
        readmode,
        tag,
        name="makedark",
        logger=logger,
        silent=silent,
        verbose=verbose,
    )

    if verbose or not silent:
        logger(name, "finished.")

    return datamean


def makeflat(
    fitspaths,
    exposuretime=None,
    detectortemperature=None,
    mindetectortemperature=None,
    maxdetectortemperature=None,
    readmode=None,
    fitspathsslice=None,
    tag=None,
    pmax=0.2,
    name="makeflat",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Make and return a flat image with the specified tag.

    The flat image is stored in the global flat image bank for use in reductions
    and written to the directory specified by
    ``horno.path.setflatfitsdirectory`` from which it can be subsequently read
    by ``horno.bake.readflat``.

    :param fitspaths:
        A pattern or list of patterns to be expanded by :func:`glob.glob`
        relative to the directory set by :func:`horno.path.setrawfitsdirectory`.
        The expansion must give a list of names of FITS files or compressed FITS
        files.

    :param exposuretime:
        A number or ``None``. If it is not ``None``, then files whose exposure
        time is not equal to the value are eliminated from the expanded list.

    :param detectortemperature:
        A number or ``None``. If it is not ``None``, then files whose rounded
        detector temperature is not equal to the value are eliminated from the
        expanded list.

    :param mindetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is less than the value are eliminated from the expanded
        list.

    :param maxdetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is greater than the value are eliminated from the expanded
        list.

    :param readmode:
        A read mode as a string or ``None``. If it is not ``None``, then files
        whose read mode is not equal to the value are eliminated from the
        expanded list.

    :param fitspathsslice:
        A slice, either of the string ``"firsthalf"`` or ``"secondhalf"``, or
        ``None``. If it is not ``None``, then the expanded and filtered list is
        sliced before being returned. The special values ``"firsthalf"`` or
        ``"secondhalf"`` refer, as might be expected, to slices containing the
        first half and second half of the file names.

    :param tag: An optional tag identifying the flat image. Defaults to
        ``None``.

    :param show: Show the flat image using ``horno.image.show``. Defaults to
        ``True``.

    :param name: Standard logger parameter. Defaults to "makeflat".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :raises FileNotFoundError: If no flat files match the supplied parameters.
    :raises RuntimeError: If no flat files are accepted.

    :return: The unsplit data array corresponding to the flat image.
    """

    logger = horno.log.getlogger(logger)

    if tag is None:
        tagtext = ""
    else:
        tagtext = ' (with tag "%s")' % tag

    if verbose or not silent:
        logger(name, "making flat%s from %s." % (tagtext, fitspaths))

    logger(name, "making flat without mask.")

    fitspathlist = horno.path.getrawfitspaths(
        fitspaths,
        exposuretime=exposuretime,
        readmode=readmode,
        detectortemperature=detectortemperature,
        mindetectortemperature=mindetectortemperature,
        maxdetectortemperature=maxdetectortemperature,
        fitspathsslice=fitspathsslice,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )

    if len(fitspathlist) == 0:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), fitspath)
        return

    headerlist = []
    datalist = []
    fitsbasenamelist = []
    medianlist = []
    qlist = []
    ulist = []
    plist = []
    for fitspath in fitspathlist:
        fitsbasename = os.path.basename(fitspath)
        try:
            header, data = bake(
                fitspath,
                name="makeflat",
                dooffset=True,
                dotrim=True,
                dodark=True,
            )
        except RuntimeError as e:
            if verbose:
                logger(name, "rejecting %s: %s" % (fitsbasename, e))
            continue
        centeryslice = slice(int(data.shape[0] * 1 / 4), int(data.shape[0] * 3 / 4))
        centerxslice = slice(int(data.shape[1] * 1 / 4), int(data.shape[1] * 3 / 4))
        if np.isnan(data[centeryslice, centerxslice]).all():
            if verbose:
                logger(
                    name,
                    "rejecting %s: no valid data in center."
                    % os.path.basename(fitspath),
                )
                continue
        median = np.nanmedian(data[centeryslice, centerxslice])
        if verbose:
            logger(name, "median in center is %.2f DN." % median)
        if median > horno.instrument.flatmax(header):
            if verbose:
                logger(
                    name, "rejecting %s: median in center is too high." % fitsbasename
                )
            continue

        centeryslice = slice(
            int(data.shape[0] / 2 * 1 / 4), int(data.shape[0] / 2 * 3 / 4)
        )
        centerxslice = slice(
            int(data.shape[1] / 2 * 1 / 4), int(data.shape[1] / 2 * 3 / 4)
        )
        median00 = np.nanmedian(data[0::2, 0::2][centeryslice, centerxslice])
        median01 = np.nanmedian(data[0::2, 1::2][centeryslice, centerxslice])
        median10 = np.nanmedian(data[1::2, 0::2][centeryslice, centerxslice])
        median11 = np.nanmedian(data[1::2, 1::2][centeryslice, centerxslice])

        if verbose:
            logger(
                name,
                "normalizing 00, 01, 10, and 11 pixels by %.1f, %.1f, %.1f, and %.1f."
                % (median00, median01, median10, median11),
            )

        q = (median00 - median11) / (median00 + median11)
        u = (median01 - median10) / (median01 + median10)
        p = np.sqrt(np.square(q) + np.square(u))
        if verbose:
            logger(
                name,
                "apparent polarization in flat is q = %+.3f, u = %+.3f, and p = %.3f."
                % (q, u, p),
            )
        if p > pmax:
            if verbose:
                logger(
                    name,
                    "rejecting %s: apparent polarization is too high." % fitsbasename,
                )
            continue

        if verbose:
            logger(name, "accepting %s." % fitsbasename)

        data[0::2, 0::2] /= median00
        data[0::2, 1::2] /= median01
        data[1::2, 0::2] /= median10
        data[1::2, 1::2] /= median11

        headerlist.append(header)
        datalist.append(data)
        fitsbasenamelist.append(fitsbasename)
        medianlist.append(median)
        qlist.append(q)
        ulist.append(u)
        plist.append(p)

    if len(datalist) == 0:
        raise RuntimeError("no files accepted.")

    if verbose or not silent:
        logger(name, "averaging %d flats with rejection." % (len(datalist)))
        for fitsbasename, median, q, u, p in zip(
            fitsbasenamelist, medianlist, qlist, ulist, plist
        ):
            logger(
                name,
                "%s: median = %4.0f DN, q = %+.3f, u = %+.3f, and p = %.3f."
                % (fitsbasename, median, q, u, p),
            )

    datamean, datasigma = horno.image.clippedmeanandsigma(datalist, sigma=3, axis=0)

    if verbose or not silent:
        logger(name, "making mask.")

    maskdata = np.ones(datamean.shape, dtype="float32")

    logger(name, "masking nan values.")
    maskdata[np.isnan(datamean)] = 0

    if verbose:
        logger(name, "masking inf values.")
    maskdata[np.isinf(datamean)] = 0

    if verbose:
        logger(name, "masking globally low pixels.")
    maskdata[np.where(datamean < 0.80)] = 0

    if verbose:
        logger(name, "masking locally high or low pixels.")
    low = horno.image.medianfilter(datamean, 7)
    high = datamean / low
    maskdata[np.where(high < 0.9)] = 0
    maskdata[np.where(high > 1.1)] = 0

    if verbose:
        logger(name, "masking pixels with at least two masked neighbors.")
    # Grow the mask so that any pixel with at least 2 neigboring bad pixels is also bad.
    grow = horno.image.uniformfilter(maskdata, size=3)
    maskdata[np.where(grow <= 7 / 9)] = 0

    if verbose or not silent:
        logger(name, "fraction of masked pixels is %.5f." % (1 - np.nanmean(maskdata)))
    centeryslice = slice(int(maskdata.shape[0] * 1 / 4), int(maskdata.shape[0] * 3 / 4))
    centerxslice = slice(int(maskdata.shape[1] * 1 / 4), int(maskdata.shape[1] * 3 / 4))
    if verbose or not silent:
        logger(
            name,
            "fraction of masked pixels in center is %.5f."
            % (1 - np.nanmean(maskdata[centeryslice, centerxslice])),
        )

    horno.image.show(maskdata, zrange=True)

    if verbose or not silent:
        logger(name, "making flat with mask.")

    maskeddatalist = []
    for data in datalist:
        data[np.where(maskdata == 0)] = np.nan
        data /= np.nanmedian(data)
        maskeddatalist.append(data)

    if verbose or not silent:
        logger(name, "averaging %d flats with rejection." % (len(maskeddatalist)))
    datamean, datasigma = horno.image.clippedmeanandsigma(
        maskeddatalist, sigma=3, axis=0
    )

    mean, sigma = horno.image.clippedmeanandsigma(datamean, sigma=5)
    if verbose or not silent:
        logger(name, "flat is %.2f ± %.3f." % (mean, sigma))

    sigma = horno.image.clippedmean(datasigma, sigma=5) / math.sqrt(len(maskeddatalist))
    if verbose or not silent:
        logger(name, "estimated noise in flat is %.4f." % sigma)

    _setflatdata(datamean)
    writeflat(
        tag=tag,
        name="makeflat",
        logger=logger,
        silent=silent,
        verbose=verbose,
    )

    if verbose or not silent:
        logger(name, "finished.")

    return datamean


def makeobjects(
    fitspaths,
    exposuretime=None,
    detectortemperature=None,
    mindetectortemperature=None,
    maxdetectortemperature=None,
    readmode=None,
    fitspathsslice=None,
    dooffset=True,
    dotrim=True,
    dodark=True,
    doflat=True,
    dosplit=True,
    dorotate=True,
    demosaicingalgorithm="independent-2x2",
    name="makeobjects",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Return a list of reduced object images as headers and data arrays.

    The object images are selected by expanding ``fitspaths`` and then filtering
    according to ``exposuretime``, ``detectortemperature``,
    ``mindetectortemperature``,  ``maxdetectortemperature``, ``readmode``, and
    ``fitspathsslice``.

    Each selected object image is is read and reduced. By default, reduction
    consists of removing the offset, trimming, subtracting an appropriate dark
    with the same temperature, exposure time, and read mode, dividing by a flat
    field, demosaicing into a split image, and rotating to the standard
    orientation. These steps can ne individually enabled or disabled by the
    parameters ``dooffset``, ``dotrim``, ``dodark``, ``doflat``, ``dosplit``,
    and ``dorotate``.

    The demosaicing algorithm can be selected by the ``demosaicalgorithm`` parameter.

    :param fitspaths:
        A pattern or list of patterns to be expanded by :func:`glob.glob`
        relative to the directory set by :func:`horno.path.setrawfitsdirectory`.
        The expansion must give a list of names of FITS files or compressed FITS
        files.

    :param exposuretime:
        A number or ``None``. If it is not ``None``, then files whose exposure
        time is not equal to the value are eliminated from the expanded list.

    :param detectortemperature:
        A number or ``None``. If it is not ``None``, then files whose rounded
        detector temperature is not equal to the value are eliminated from the
        expanded list.

    :param mindetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is less than the value are eliminated from the expanded
        list.

    :param maxdetectortemperature:
        A number or ``None``. If it is not ``None``, then files whose detector
        temperature is greater than the value are eliminated from the expanded
        list.

    :param readmode:
        A read mode as a string or ``None``. If it is not ``None``, then files
        whose read mode is not equal to the value are eliminated from the
        expanded list.

    :param fitspathsslice:
        A slice, either of the string ``"firsthalf"`` or ``"secondhalf"``, or
        ``None``. If it is not ``None``, then the expanded and filtered list is
        sliced before being returned. The special values ``"firsthalf"`` or
        ``"secondhalf"`` refer, as might be expected, to slices containing the
        first half and second half of the file names.

    :param dooffset: Correct for the offset. Defaults to ``True``.
    :param dotrim: Trim the image. Defaults to ``True``.
    :param dodark: Subtract a dark. Defaults to ``True``.
    :param doflat: Divided by a flat. Defaults to ``True``.
    :param dosplit: Split into planes. Defaults to ``True``.
    :param dorotate: Rotated to the standard orientation. Defaults to ``True``.
    :param demosaicingalgorithm: The demosaicing algorithm to use when splitting
        the image. The options are ``"independent-2x2"`` and
        ``"independent-3x3"``. Defaults to ``"independent-2x2"``.

    :param name: Standard logger parameter. Defaults to "getrawfitspaths".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :return: A list of headers and data arrays of the reduced object images.
    """

    logger = horno.log.getlogger(logger)

    ############################################################################

    if verbose or not silent:
        logger(name, "making objects from %s." % fitspaths)

    ############################################################################

    fitspathlist = horno.path.getrawfitspaths(
        fitspaths,
        exposuretime=exposuretime,
        readmode=readmode,
        detectortemperature=detectortemperature,
        mindetectortemperature=mindetectortemperature,
        maxdetectortemperature=maxdetectortemperature,
        fitspathsslice=fitspathsslice,
        name=name,
        logger=logger,
        silent=silent,
        verbose=verbose,
    )

    if len(fitspathlist) == 0:
        logger(name, "ERROR: no object files found.")
        return

    headerlist = []
    datalist = []
    for fitspath in fitspathlist:
        if verbose or not silent:
            logger(name, "making object from file %s." % os.path.basename(fitspath))
        header, data = bake(
            fitspath,
            name="makeobjects",
            dooffset=dooffset,
            dotrim=dotrim,
            dodark=dodark,
            doflat=doflat,
            dosplit=dosplit,
            dorotate=dorotate,
            demosaicingalgorithm=demosaicingalgorithm,
            silent=silent,
            verbose=verbose,
        )

        headerlist.append(header)
        datalist.append(data)

    ############################################################################

    if verbose or not silent:
        logger(name, "finished.")

    return headerlist, datalist
