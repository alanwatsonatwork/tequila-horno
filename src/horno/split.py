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


def makedata(I, Q, U, Ivariance, Qvariance, Uvariance):
    """
    Return a split image with (I,Q,U) planes.

    :param I: The I plane.
    :param Q: The Q plane.
    :param U: The U plane.
    :param Ivariance: The variance of the I plane.
    :param Qvariance: The variance of the Q plane.
    :param Uvariance: The variance of the U plane.
    :return: The split image with (I,Q,U) planes and their variances corresponding to the parameters.
    """

    data = np.array([I, Q, U, Ivariance, Qvariance, Uvariance])

    # The astroalign package requires contingious arrays.
    data = np.ascontiguousarray(data)

    return data


def rotate(data, angle):
    """
    Rotate a split array by a multiple of 90 degrees.

    Rotating a split array has two parts. First, a simple rotation of the array. Second, if the angle is an odd
    multiple of 90 degrees, the sign of the Q and U planes is changed.

    :param data: A split array.
    :param angle: The rotation angle.
    :return: The split array rotated by the angle.
    """

    assert angle % 90 == 0

    data = np.rot90(data, angle // 90, axes=(1, 2))

    if angle % 180 != 0:
        data = makedata(
            I(data),
            -Q(data),
            -U(data),
            Ivariance(data),
            Qvariance(data),
            Uvariance(data),
        )

    return data


def I(data):
    """
    Return the I plane of a split image.

    :param data: A split image.
    :return: The I plane of the given data image.
    """
    return data[0]


def Q(data):
    """
    Return the Q plane of a split image.

    :param data: A split image.
    :return: The Q plane of the given data image.
    """
    return data[1]


def U(data):
    """
    Return the U plane of a split image.

    :param data: A split image.
    :return: The U plane of the given data image.
    """
    return data[2]


def Ivariance(data):
    """
    Return the I variance plane of a split image.

    :param data: A split image.
    :return: The I variance plane of the given data image.
    """
    return data[3]


def Qvariance(data):
    """
    Return the Q variance plane of a split image.

    :param data: A split image.
    :return: The Q variance plane of the given data image.
    """
    return data[4]


def Uvariance(data):
    """
    Return the U variance plane of a split image.

    :param data: A split image.
    :return: The U variance plane of the given data image.
    """
    return data[5]


def split(data, datavariance):
    """
    Return a spit image with (I,Q,U) and the corresponding variance planes.

    :param data: An unsplit image.
    :return: The corresponding split image.
    """

    data00 = data[0::2, 0::2]
    data01 = data[0::2, 1::2]
    data10 = data[1::2, 0::2]
    data11 = data[1::2, 1::2]

    datavariance00 = datavariance[0::2, 0::2]
    datavariance01 = datavariance[0::2, 1::2]
    datavariance10 = datavariance[1::2, 0::2]
    datavariance11 = datavariance[1::2, 1::2]

    # Use the nominal order 0, 45, 90, and 135 degrees.
    I = 0.5 * (data00 + data01 + data11 + data10)
    Q = data00 - data11
    U = data01 - data10

    Ivariance = (0.5**2) * (
        datavariance00 + datavariance01 + datavariance10 + datavariance11
    )
    Qvariance = datavariance00 + datavariance11
    Uvariance = datavariance01 + datavariance10

    return makedata(I, Q, U, Ivariance, Qvariance, Uvariance)
