from datetime import datetime

import horno.image
import horno.split

import math
import numpy as np


def exposuretime(header):
    return float(header["EXPTIME"])


def detectortemperature(header):
    return 0.5 * (float(header["SDTTM"]) + float(header["EDTTM"]))


def readmode(header):
    return header["READMODE"]


_detectorgainandreadnoise = {
    0: {"gain": 3.0, "readnoise": 2.85},
    1: {"gain": 2.8, "readnoise": 2.64},
    2: {"gain": 2.8, "readnoise": 2.67},
    4: {"gain": 2.9, "readnoise": 2.73},
    8: {"gain": 2.6, "readnoise": 2.44},
    16: {"gain": 2.4, "readnoise": 2.30},
    32: {"gain": 2.1, "readnoise": 1.97},
    64: {"gain": 1.4, "readnoise": 1.29},
    128: {"gain": 1.3, "readnoise": 0.63},
    256: {"gain": 1.2, "readnoise": 0.14},
}


def _gainsetting(readmode):
    return int(readmode.split("-")[1])


def gain(header):
    return _detectorgainandreadnoise[_gainsetting(readmode(header))]["gain"]


def readnoise(header):
    return _detectorgainandreadnoise[_gainsetting(readmode(header))]["readnoise"]


def datamin(header):
    return 0


def datamax(header):
    return 4095


def offsetxslice(header):
    return slice(4110, 4116)


def offsetyslice(header):
    return slice(0, 2998)


def trimyslice(header):
    return slice(0, 2998)


def trimxslice(header):
    return slice(4, 4110)


def trimyslice(header):
    return slice(0, 2998)


def rotation(header):

    # The detector can be rotated on the sky by a multiple of 90 degrees. This
    # rotation is given by SMTMRO in the header.

    return -header["SMTMRO"]


def flatmax(header):
    return 3000
