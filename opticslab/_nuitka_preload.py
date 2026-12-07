"""Static import manifest so Nuitka bundles all stdlib + NumPy/SciPy modules used by T1-T20."""
import argparse  # noqa: F401
import ast  # noqa: F401
import cmath  # noqa: F401
import collections  # noqa: F401
import concurrent.futures  # noqa: F401
import copy  # noqa: F401
import dataclasses  # noqa: F401
import glob  # noqa: F401
import hashlib  # noqa: F401
import html  # noqa: F401
import json  # noqa: F401
import math  # noqa: F401
import operator  # noqa: F401
import os  # noqa: F401
import re  # noqa: F401
import subprocess  # noqa: F401
import sys  # noqa: F401
import time  # noqa: F401
import traceback  # noqa: F401

import numpy  # noqa: F401
import scipy.interpolate  # noqa: F401
import scipy.ndimage  # noqa: F401
import scipy.optimize  # noqa: F401
import scipy.signal  # noqa: F401
import scipy.spatial  # noqa: F401
import scipy.special  # noqa: F401
