"""
The :mod:`horno.split` module has procedures to handle split images.

Unsplit images are 2D images with superpixels take through polarizing filters at
0, 45, 90, and 135 degrees. They have the same format as trimmed, raw Polarsens™
images (but may have undergone additional processing beyond trimming).

Split images are 3D arrays with (I,Q,U) planes each of which is a 2D array.
Split images are more convenient for stacking.

"""

import numpy as np

# Split images are mainly for facilitating stacking.
#
# For split images, we have the choice to use the raw planes (00, 01, 10, and
# 11), the (I, Q, U) planes, or the (I, q, u) planes. These have different
# advantages and disadvantages.
#
# One advantage of (I, Q, U) and (I, q, u) over the raw planes is that stars
# have the same centers in both.
#
# One advantage of (I, q, u) over (I, Q, U) is that we can construct it in such
# a way that errors are uncorrelated between q and u.
#
# Similarly, one advantage of the raw planes is that errors are completely
# uncorrelated between planes.


def makesplit(data):
    """
    Return a spit image with (I,Q,U) planes.

    :param data: An unsplit image.
    :return: The corresponding split image.
    """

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
