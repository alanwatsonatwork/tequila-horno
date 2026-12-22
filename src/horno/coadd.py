import horno.log

import math
import astropy.io.fits
import matplotlib.pyplot as plt
import horno.bake
import horno.image
import numpy as np
import os.path
import astroalign

np.seterr(invalid="ignore")


def alignobjects(
    headerlist,
    datalist,
    shiftslist=None,
    referencedata=None,
    noutput=None,
    show=True,
    findkwargs={},
    name="alignobjects",
    logger=None,
    silent=False,
    verbose=False,
):

    logger = horno.log.getlogger(logger)

    if shiftslist is None:

        if verbose:
            logger(name, "determining shifts.")

        shiftslist = []

        if referencedata is None:
            if verbose:
                logger(name, "using first image as reference.")
            referencedata = datalist[0]

        referenceI = horno.split.I(referencedata)

        for header, data in zip(headerlist, datalist):

            fitsname = os.path.basename(header["ORIGNAME"])

            if not silent or verbose:
                logger(name, "determining offset for object %s." % fitsname)

            I = horno.split.I(data)

            try:
                T, (sourcexy, targetxy) = astroalign.find_transform(
                    I, referenceI, **findkwargs
                )

            except:
                if show:
                    horno.image.show(
                        I,
                        zscale=True,
                    )
                logger(name, "warning: unable to determine offsets for %s." % fitsname)
                continue

            if verbose:
                logger(name, "found %d stars in reference image." % len(targetxy))
                logger(name, "found %d stars in image." % len(sourcexy))

            ax = T.params[0, 0]
            ay = T.params[1, 0]
            theta = math.atan2(ay, ax)
            k = round(np.degrees(theta) / 90)
            if k != 0:
                logger(name, "warning: %s has an unexpected rotation." % fitsname)
                continue

            dx = round(T.params[0, 2])
            dy = round(T.params[1, 2])

            if verbose:
                logger(name, "shifts are dy = %+d and dx = %+d." % (dy, dx))

            if show:
                sourcexy = np.array(sourcexy)
                targetxy = np.array(targetxy) - np.array([dx, dy])
                horno.image.show(
                    I,
                    aperturexy=sourcexy,
                    apertureradius=20,
                    aperturecolor="cyan",
                    secondaperturexy=targetxy,
                    secondapertureradius=40,
                    secondaperturecolor="violet",
                    zscale=True,
                )

            shiftslist.append([dy, dx])

    aligneddatalist = []

    for header, data, shift in zip(headerlist, datalist, shiftslist):

        fitsname = os.path.basename(header["ORIGNAME"])

        if not silent or verbose:
            logger(name, "aligning object %s." % fitsname)

        dy = shift[0]
        dx = shift[1]

        datanz = data.shape[0]
        if noutput is None:
            noutput = 2 * max(data.shape[1], data.shape[2])

        marginy = (noutput - data.shape[1]) // 2
        marginx = (noutput - data.shape[2]) // 2

        y0 = marginy + dy
        x0 = marginx + dx
        y1 = y0 + data.shape[1]
        x1 = x0 + data.shape[2]

        aligneddata = np.full((datanz, noutput, noutput), np.nan)
        aligneddata[:, y0:y1, x0:x1] = data

        aligneddatalist.append(aligneddata)

    if not silent or verbose:
        logger(name, "aligned %d of %d images." % (len(aligneddatalist), len(datalist)))
        logger(name, "finished.")

    return aligneddatalist


def coaddobjects(
    aligneddatalist,
    show=True,
    name="coaddobjects",
    logger=None,
    silent=False,
    verbose=False,
):

    logger = horno.log.getlogger(logger)

    if not silent or verbose:
        logger(name, "coadding %d objects." % len(aligneddatalist))

    alignedplanelist = [horno.split.meanA(data) for data in aligneddatalist]
    meanA = horno.image.mean(alignedplanelist, axis=0)
    alignedplanelist = [horno.split.meanB(data) for data in aligneddatalist]
    meanB = horno.image.mean(alignedplanelist, axis=0)
    alignedplanelist = [horno.split.meanC(data) for data in aligneddatalist]
    meanC = horno.image.mean(alignedplanelist, axis=0)
    alignedplanelist = [horno.split.meanD(data) for data in aligneddatalist]
    meanD = horno.image.mean(alignedplanelist, axis=0)

    alignedplanelist = [horno.split.varianceA(data) for data in aligneddatalist]
    varianceA = np.nansum(alignedplanelist, axis=0) / (
        np.count_nonzero(~np.isnan(alignedplanelist), axis=0) ** 2
    )
    alignedplanelist = [horno.split.varianceB(data) for data in aligneddatalist]
    varianceB = np.nansum(alignedplanelist, axis=0) / (
        np.count_nonzero(~np.isnan(alignedplanelist), axis=0) ** 2
    )
    alignedplanelist = [horno.split.varianceC(data) for data in aligneddatalist]
    varianceC = np.nansum(alignedplanelist, axis=0) / (
        np.count_nonzero(~np.isnan(alignedplanelist), axis=0) ** 2
    )
    alignedplanelist = [horno.split.varianceD(data) for data in aligneddatalist]
    varianceD = np.nansum(alignedplanelist, axis=0) / (
        np.count_nonzero(~np.isnan(alignedplanelist), axis=0) ** 2
    )

    data = horno.split.makedata(
        meanA,
        meanB,
        meanC,
        meanD,
        varianceA,
        varianceB,
        varianceC,
        varianceD,
    )

    if show:
        horno.image.show(horno.split.I(data), zscale=True)
        horno.image.show(horno.split.Q(data), zscale=True)
        horno.image.show(horno.split.U(data), zscale=True)
        horno.image.show(np.sqrt(horno.split.Ivariance(data)), zscale=True)
        horno.image.show(np.sqrt(horno.split.Qvariance(data)), zscale=True)
        horno.image.show(np.sqrt(horno.split.Uvariance(data)), zscale=True)

    if not silent or verbose:
        logger(name, "finished.")

    return data
