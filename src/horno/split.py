"""
The :mod:`horno.split` module has procedures to handle split images.

Combined or unsplit images are 2D images with pixels with polarizing filters at
0, 45, 90, and 135 degrees mixed spatially. They have the same format as
trimmed, raw Polarsens™ images (but may have undergone additional processing
beyond trimming).

Split images are 3D arrays with the 0, 45, 90, and 135 degree planes separated.
Each plane is a 2D array. They also have corresponding variance planes. Split
images are more convenient for aligning and rotating.

"""

import numpy as np

# Split images are mainly for facilitating alignment and rotation.
#
# For split images, we have the choice to use the raw planes (0, 45, 90, and
# 135), the (I, Q, U) planes, or the (I, q, u) planes. These have different
# advantages and disadvantages.
#
# The (I, Q, U) and (I, q, u) over the raw planes is that stars have the same
# centers in both even with the simple 2x2 demosaicing scheme. However, this
# advantage can be also be obtained when using raw planes by not using them
# explicitly, but always in combinations corresponding to (I,Q,U) or (I,q,u).
#
# One advantage of (I, q, u) over (I, Q, U) is that we can construct it in such
# a way that errors are uncorrelated between q and u.
#
# One advantage of the raw planes is that errors are completely uncorrelated
# between planes and that it is possible to derive (I,Q,U) and (I,q,u) and their
# variances.
#
# Given these considerations, we use the raw planes in split images. We
# denominate them A, B, C, and D for conciseness, corresponding to 0, 45, 90,
# and 135 degrees.


def issplitimage(x):
    return isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[0] == 8


def makedata(
    meanA,
    meanB,
    meanC,
    meanD,
    varianceA,
    varianceB,
    varianceC,
    varianceD,
):
    """
    Return a split image corresponding to the given mean and variance planes.

    :param meanA: The mean A plane (0 degree).
    :param meanB: The mean B plane (45 degree).
    :param meanC: The mean C plane (90 degree).
    :param meanD: The mean D plane (135 degree).
    :param varianceA: The variance of the mean A plane.
    :param varianceB: The variance of the mean B plane.
    :param varianceC: The variance of the mean C plane.
    :param varianceD: The variance of the mean D plane.
    :return: The split image with mean A, B, C, and D planes and the corresponding variances planes.
    """

    data = np.array(
        [
            meanA,
            meanB,
            meanC,
            meanD,
            varianceA,
            varianceB,
            varianceC,
            varianceD,
        ]
    )

    # The astroalign package requires contingious arrays.
    data = np.ascontiguousarray(data)

    return data


def rotate(data, angle):
    """
    Rotate a split image by a multiple of 90 degrees.

    Rotating a split image has two parts. First, a simple rotation of each plane
    of the array. Second, if the angle is an odd multiple of 90 degrees, the A
    and C planes and the B and D planes are interchanged.

    :param data: A split image.
    :param angle: The rotation angle.
    :return: The split image rotated by the angle.
    """

    assert issplitimage(data)
    assert angle % 90 == 0

    data = np.rot90(data, angle // 90, axes=(1, 2))

    if angle % 180 != 0:
        data = makedata(
            meanC(data),
            meanD(data),
            meanA(data),
            meanB(data),
            varianceC(data),
            varianceD(data),
            varianceA(data),
            varianceB(data),
        )

    return data


def meanA(data):
    """
    Return the mean A plane of a split image.

    :param data: A split image.
    :return: The mean A plane of the given split image.
    """
    assert issplitimage(data)
    return data[0]


def meanB(data):
    """
    Return the mean B plane of a split image.

    :param data: A split image.
    :return: The mean B plane of the given split image.
    """
    assert issplitimage(data)
    return data[1]


def meanC(data):
    """
    Return the mean C plane of a split image.

    :param data: A split image.
    :return: The mean C plane of the given split image.
    """
    assert issplitimage(data)
    return data[2]


def meanD(data):
    """
    Return the mean D plane of a split image.

    :param data: A split image.
    :return: The mean D plane of the given split image.
    """
    assert issplitimage(data)
    return data[3]


def varianceA(data):
    """
    Return the variance A plane of a split image.

    :param data: A split image.
    :return: The variance A plane of the given split image.
    """
    assert issplitimage(data)
    return data[4]


def varianceB(data):
    """
    Return the variance B plane of a split image.

    :param data: A split image.
    :return: The variance B plane of the given split image.
    """
    assert issplitimage(data)
    return data[5]


def varianceC(data):
    """
    Return the variance C plane of a split image.

    :param data: A split image.
    :return: The variance C plane of the given split image.
    """
    assert issplitimage(data)
    return data[6]


def varianceD(data):
    """
    Return the variance D plane of a split image.

    :param data: A split image.
    :return: The variance D plane of the given split image.
    """
    assert issplitimage(data)
    return data[7]


def I(data):
    """
    Return the calculated I of a split image.

    :param data: A split image.
    :return: The calculated I of the given data image.
    """
    assert issplitimage(data)
    return 0.5 * (meanA(data) + meanB(data) + meanC(data) + meanD(data))


def Ivariance(data):
    """
    Return the calculated I variance of a split image.

    :param data: A split image.
    :return: The calculated I variance of the given data image.
    """
    assert issplitimage(data)
    return (0.5**2) * (
        varianceA(data) + varianceB(data) + varianceC(data) + varianceD(data)
    )


def Q(data):
    """
    Return the calculated Q of a split image.

    :param data: A split image.
    :return: The calculated Q of the given data image.
    """
    assert issplitimage(data)
    return meanA(data) - meanC(data)


def U(data):
    """
    Return the calculated U of a split image.

    :param data: A split image.
    :return: The calculated U of the given data image.
    """
    assert issplitimage(data)
    return meanB(data) - meanD(data)


def Qvariance(data):
    """
    Return the calculated Q variance of a split image.

    :param data: A split image.
    :return: The calculated Q variance of the given data image.
    """
    assert issplitimage(data)
    return varianceA(data) + varianceC(data)


def Uvariance(data):
    """
    Return the calculated U variance of a split image.

    :param data: A split image.
    :return: The calculated U variance of the given data image.
    """
    assert issplitimage(data)
    return varianceB(data) + varianceD(data)


def q(data):
    """
    Return the calculated q of a split image.

    :param data: A split image.
    :return: The calculated q of the given data image.
    """
    assert issplitimage(data)
    return (meanA(data) - meanC(data)) / (meanA(data) + meanC(data))


def u(data):
    """
    Return the calculated u of a split image.

    :param data: A split image.
    :return: The calculated u of the given data image.
    """
    assert issplitimage(data)
    return (meanB(data) - meanD(data)) / (meanB(data) + meanD(data))


def qvariance(data):
    """
    Return the calculated q variance of a split image.

    :param data: A split image.
    :return: The calculated q variance of the given data image.
    """
    assert issplitimage(data)
    return (
        4
        * (varianceA(data) * meanC(data) ** 2 + varianceC(data) * meanA(data) ** 2)
        / (meanA(data) + meanC(data)) ** 4
    )


def uvariance(data):
    """
    Return the calculated u variance of a split image.

    :param data: A split image.
    :return: The calculated u variance of the given data image.
    """
    assert issplitimage(data)
    return (
        4
        * (varianceB(data) * meanD(data) ** 2 + varianceD(data) * meanB(data) ** 2)
        / (meanB(data) + meanD(data)) ** 4
    )


def split(
    combinedmeandata,
    combinedvariancedata,
    demosaicingalgorithm="independent-2x2",
):
    """
    Return a spit image corresponding to the combined (unsplit) mean and
    variance images.

    :param combineddata: A combined (unsplit) data image.
    :param combineddatavariance: A combined (unsplit) data variance image. If
        this is ``None``, then fake variance images corresponding to all NaNs
        are used.
    :param demosaicingalgorithm: The demosaicing algorithm used to split the
        data into planes. Two algorithms are available: ``"independent-2×2"``
        and ``"independent-3×3"``. (The aliases ``"independent-2x2"`` and
        ``"independent-2x2"`` are also recognized.) These average pixels with
        the same polarization in independent groups of 2×2 or 3×3 input pixels
        in the combined images to produce values in the mean planes of the split
        image. The variances are also calculated appropriately.
    :return: The corresponding split image.
    """

    if combinedvariancedata is None:
        combinedvariancedata = np.full(combinedmeandata.shape, np.nan)

    if (
        demosaicingalgorithm == "independent-2x2"
        or demosaicingalgorithm == "independent-2×2"
    ):

        meanA = combinedmeandata[0::2, 0::2]
        meanB = combinedmeandata[0::2, 1::2]
        meanC = combinedmeandata[1::2, 1::2]
        meanD = combinedmeandata[1::2, 0::2]

        varianceA = combinedvariancedata[0::2, 0::2]
        varianceB = combinedvariancedata[0::2, 1::2]
        varianceC = combinedvariancedata[1::2, 1::2]
        varianceD = combinedvariancedata[1::2, 0::2]

    elif (
        demosaicingalgorithm == "independent-3x3"
        or demosaicingalgorithm == "independent-3×3"
    ):

        unsplitny, unsplitnx = combinedmeandata.shape

        splitny = unsplitny // 3
        splitnx = unsplitnx // 3

        meanA = np.zeros([splitny, splitnx])
        meanB = np.zeros([splitny, splitnx])
        meanC = np.zeros([splitny, splitnx])
        meanD = np.zeros([splitny, splitnx])

        varianceA = np.zeros([splitny, splitnx])
        varianceB = np.zeros([splitny, splitnx])
        varianceC = np.zeros([splitny, splitnx])
        varianceD = np.zeros([splitny, splitnx])

        for iy in range(0, splitny):
            for ix in range(0, splitnx):

                meancenter = combinedmeandata[iy * 3 + 1, ix * 3 + 1]
                meancorners = 0.25 * (
                    combinedmeandata[iy * 3 + 0, ix * 3 + 0]
                    + combinedmeandata[iy * 3 + 2, ix * 3 + 0]
                    + combinedmeandata[iy * 3 + 0, ix * 3 + 2]
                    + combinedmeandata[iy * 3 + 2, ix * 3 + 2]
                )
                meanvertical = 0.5 * (
                    combinedmeandata[iy * 3 + 0, ix * 3 + 1]
                    + combinedmeandata[iy * 3 + 2, ix * 3 + 1]
                )
                meanhorizontal = 0.5 * (
                    combinedmeandata[iy * 3 + 1, ix * 3 + 0]
                    + combinedmeandata[iy * 3 + 1, ix * 3 + 2]
                )

                variancecenter = combinedvariancedata[iy * 3 + 1, ix * 3 + 1]
                variancecorners = (0.25**2) * (
                    combinedvariancedata[iy * 3 + 0, ix * 3 + 0]
                    + combinedvariancedata[iy * 3 + 2, ix * 3 + 0]
                    + combinedvariancedata[iy * 3 + 0, ix * 3 + 2]
                    + combinedvariancedata[iy * 3 + 2, ix * 3 + 2]
                )
                variancevertical = (0.5**2) * (
                    combinedvariancedata[iy * 3 + 0, ix * 3 + 1]
                    + combinedvariancedata[iy * 3 + 2, ix * 3 + 1]
                )
                variancehorizontal = (0.5**2) * (
                    combinedvariancedata[iy * 3 + 1, ix * 3 + 0]
                    + combinedvariancedata[iy * 3 + 1, ix * 3 + 2]
                )

                if iy % 2 == 0 and ix % 2 == 0:
                    meanA[iy, ix] = meancorners
                    meanB[iy, ix] = meanvertical
                    meanC[iy, ix] = meancenter
                    meanD[iy, ix] = meanhorizontal
                    varianceA[iy, ix] = variancecorners
                    varianceB[iy, ix] = variancevertical
                    varianceC[iy, ix] = variancecenter
                    varianceD[iy, ix] = variancehorizontal

                elif iy % 2 == 0 and ix % 2 == 1:
                    meanA[iy, ix] = meanvertical
                    meanB[iy, ix] = meancorners
                    meanC[iy, ix] = meanhorizontal
                    meanD[iy, ix] = meancenter
                    varianceA[iy, ix] = variancevertical
                    varianceB[iy, ix] = variancecorners
                    varianceC[iy, ix] = variancehorizontal
                    varianceD[iy, ix] = variancecenter

                elif iy % 2 == 1 and ix % 2 == 0:
                    meanA[iy, ix] = meanhorizontal
                    meanB[iy, ix] = meancenter
                    meanC[iy, ix] = meanvertical
                    meanD[iy, ix] = meancorners
                    varianceA[iy, ix] = variancehorizontal
                    varianceB[iy, ix] = variancecenter
                    varianceC[iy, ix] = variancevertical
                    varianceD[iy, ix] = variancecorners

                elif iy % 2 == 1 and ix % 2 == 1:
                    meanA[iy, ix] = meancenter
                    meanB[iy, ix] = meanhorizontal
                    meanC[iy, ix] = meancorners
                    meanD[iy, ix] = meanvertical
                    varianceA[iy, ix] = variancecenter
                    varianceB[iy, ix] = variancehorizontal
                    varianceC[iy, ix] = variancecorners
                    varianceD[iy, ix] = variancevertical

    else:

        raise RuntimeError('unknown demosaicing algorithm "%s".' % demosaicingalgorithm)

    return makedata(
        meanA,
        meanB,
        meanC,
        meanD,
        varianceA,
        varianceB,
        varianceC,
        varianceD,
    )
