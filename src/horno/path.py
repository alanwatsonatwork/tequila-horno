import glob
import os.path

import horno.fits
import horno.instrument

rawfitsdirectory = "."
darkfitsdirectory = "."
flatfitsdirectory = "."


def setrawfitsdirectory(
    directory,
    name="setrawfitsdirectory",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Set the directory for raw FITS file.

    Raw FITS files will be searched for and read relative to the directory argument. Initially, they are searched for and read relative to ".".

    :param directory: The directory relative to which raw FITS files will be read.
    :param name: Standard logger parameter. Defaults to "setrawfitsdirectory".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.
    """

    logger = horno.log.getlogger(logger)

    if verbose or not silent:
        logger(name, 'setting raw FITS directory to "%s".' % (directory))

    global rawfitsdirectory
    rawfitsdirectory = directory


def setdarkfitsdirectory(
    directory,
    name="setdarkfitsdirectory",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Set the directory for baked dark FITS files.

    Baked dark FITS files will be searched for, read, and written relative to
    the directory argument. Initially, they are searched for, read, and written
    relative to ".".

    :param directory: The directory relative to which baked dark FITS files will be
        searched for, read, and written.
    :param name: Standard logger parameter. Defaults to "setdarkfitsdirectory".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.
    """

    logger = horno.log.getlogger(logger)

    if verbose or not silent:
        logger(name, 'setting dark FITS directory to "%s".' % (directory))

    global darkfitsdirectory
    darkfitsdirectory = directory


def setflatfitsdirectory(
    directory,
    name="setflatfitsdirectory",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Set the directory for baked flat FITS files.

    Baked flat FITS files will be searched for, read, and written relative to
    the directory argument. Initially, they are searched for, read, and written
    relative to ".".

    :param directory: The directory relative to which baked flat FITS files will
            be searched for, read, and written.
    :param name: Standard logger parameter. Defaults to "setdarkfitsdirectory".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.
    """

    logger = horno.log.getlogger(logger)

    if verbose or not silent:
        logger(name, 'setting flat FITS directory to "%s".' % (directory))

    global flatfitsdirectory
    flatfitsdirectory = directory


def getrawfitspath(relativepath):
    """
    Return the full path of a raw FITS file.

    :param relativepath: The relative path of the raw FITS file.
    :return: The directory set by :func:`horno.path.setrawfitsdirectory` joined to the relative path argument.
    """

    return os.path.join(rawfitsdirectory, relativepath)


def getdarkfitspath(relativepath):
    """
    Return the full path of a baked dark FITS file.

    :param relativepath: The relative path of the bake dark FITS file.
    :return: The directory set by :func:`horno.path.setdarkfitsdirectory` joined to the relative path argument.
    """
    return os.path.join(darkfitsdirectory, relativepath)


def getflatfitspath(relativepath):
    """
    Return the full path of a baked flat FITS file.

    :param relativepath: The relative path of the baked flat FITS file.
    :return: The directory set by :func:`horno.path.setflatfitsdirectory` joined to the relative path argument.
    """
    return os.path.join(flatfitsdirectory, relativepath)


def getrawfitspaths(
    relativepaths,
    exposuretime=None,
    detectortemperature=None,
    maxdetectortemperature=None,
    mindetectortemperature=None,
    readmode=None,
    fitspathsslice=None,
    name="getrawfitspaths",
    logger=None,
    silent=False,
    verbose=False,
):
    """
    Return an expanded and filtered list of paths to FITS.

    The ``relativefitspaths`` argument will be expanded by :func:`glob.glob`
    relative to the directory set by :func:`horno.path.setrawfitsdirectory`.
    This expansion must give a list of names of FITS files or compressed FITS
    files.

    If ``exposuretime`` is not ``None``, then files which do not have that
    exposure time are eliminated from the list.

    If ``readmode`` is not ``None``, then files which do not have that readmode
    are eliminated from the list.

    If ``detectortemperature`` is not ``None``, then files for which the rounded
    detector temperature is not equal to the value are eliminated from the list.

    If ``maxdetectortemperature`` is not ``None``, then files for which the
    detector temperature is greater than the value are eliminated from the list.

    If ``mindetectortemperature`` is not ``None``, then files for which the
    detector temperature is less than the value are eliminated from the list.

    Finally, if ``fitspathsslice`` is not ``None``, then this list is sliced.

    :param relativefitspaths: A pattern to be expanded by :func:`glob.glob`. The
        expansion must give a list of names of FITS files or compressed FITS
        files.

    :param exposuretime: A number or ``None``. If it is not ``None``, then
        files whose exposure time is not equal to the value are eliminated from
        the expanded list.

    :param detectortemperature: A number or ``None``. If it is not ``None``,
        then files whose rounded detector temperature is not equal to the value
        are eliminated from the expanded list.

    :param maxdetectortemperature: A number or ``None``. If it is not ``None``,
        then files whose detector temperature is greater than the value are
        eliminated from the expanded list.

    :param mindetectortemperature: A number or ``None``. If it is not ``None``,
        then files whose detector temperature is less than the value are
        eliminated from the expanded list.

    :param readmode: A read mode as a string or ``None``. If it is not ``None``,
        then files whose read mode is not equal to the value are eliminated from
        the expanded list.

    :param fitspathsslice: A slice, either of the string ``"firsthalf"`` or
        ``"secondhalf"``, or ``None``. If it is not ``None``, then the expanded
        and filtered list is sliced before being returned. The special values
        ``"firsthalf"`` or ``"secondhalf"`` refer, as might be expected, to
        slices containing the first half and second half of the file names.

    :param name: Standard logger parameter. Defaults to "getrawfitspaths".
    :param logger: Standard logger parameter. Defaults to None.
    :param silent: Standard logger parameter. Defaults to ``False``.
    :param verbose: Standard logger parameter. Defaults to ``False``.

    :return: An expanded, filtered, and sliced list of paths to FITS files.
    """

    logger = horno.log.getlogger(logger)

    def flatten(lists):
        """
        Return a flattened list of lists.
        """
        return [item for sublist in lists for item in sublist]

    if isinstance(relativepaths, str):
        relativepaths = [relativepaths]
    relativepaths = sorted(
        flatten(
            glob.glob(relativepath, root_dir=rawfitsdirectory, recursive=True)
            for relativepath in relativepaths
        )
    )

    if exposuretime is not None:
        if verbose or not silent:
            logger(
                name,
                "selecting paths with exposure time of %d seconds."
                % round(exposuretime),
            )
        relativepaths = list(
            relativepath
            for relativepath in relativepaths
            if round(
                horno.instrument.exposuretime(
                    horno.fits.readrawheader(
                        relativepath, name=name, logger=logger, verbose=verbose
                    )
                )
            )
            == round(exposuretime)
        )
    if detectortemperature is not None:
        if verbose or not silent:
            logger(
                name,
                "selecting paths with detector temperature of %+d C."
                % round(detectortemperature),
            )
        relativepaths = list(
            relativepath
            for relativepath in relativepaths
            if round(
                horno.instrument.detectortemperature(
                    horno.fits.readrawheader(
                        relativepath, name=name, logger=logger, verbose=verbose
                    )
                )
            )
            == round(detectortemperature)
        )
    if maxdetectortemperature is not None:
        if verbose or not silent:
            logger(
                name,
                "selecting paths with detector temperature of no more than %d C."
                % round(maxdetectortemperature),
            )
        relativepaths = list(
            relativepath
            for relativepath in relativepaths
            if horno.instrument.detectortemperature(
                horno.fits.readrawheader(
                    relativepath, name=name, logger=logger, verbose=verbose
                )
            )
            <= maxdetectortemperature
        )
    if mindetectortemperature is not None:
        if verbose or not silent:
            logger(
                name,
                "selecting paths with detector temperature of no less than %d C."
                % round(mindetectortemperature),
            )
        relativepaths = list(
            relativepath
            for relativepath in relativepaths
            if horno.instrument.detectortemperature(
                horno.fits.readrawheader(
                    relativepath, name=name, logger=logger, verbose=verbose
                )
            )
            >= mindetectortemperature
        )
    if readmode is not None:
        if verbose or not silent:
            logger(name, "selecting paths with read mode of %s." % readmode)
        relativepaths = list(
            relativepath
            for relativepath in relativepaths
            if horno.instrument.readmode(
                horno.fits.readrawheader(
                    relativepath, name=name, logger=logger, verbose=verbose
                )
            )
            == readmode
        )
    if fitspathsslice == "firsthalf":
        if verbose or not silent:
            logger(name, "selecting first half of files.")
        fitspathsslice = slice(None, len(relativepaths) // 2)
    elif fitspathsslice == "secondhalf":
        if verbose or not silent:
            logger(name, "selecting second half of files.")
        fitspathsslice = slice(len(relativepaths) // 2, None)
    if fitspathsslice is not None:
        if verbose or not silent:
            logger(name, "selecting given slice of files.")
        relativepaths = relativepaths[fitspathsslice]
    return relativepaths
