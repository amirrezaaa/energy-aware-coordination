"""The 20 predefined paths of the intersection, each returned as an (n, 2) array.

Paths consist of straight segments, circular arcs and a few cubic curves, and run in
the direction of travel. Coordinates are in metres.
"""
import numpy as np


def path_1(n):
    x = np.linspace(-18, 14, n)
    y = np.full_like(x, np.nan)
    line = x <= 0
    y[line] = 4
    arc = (0 < x) & (x < 8)
    y[arc] = -np.sqrt(64 - x[arc] ** 2) + 12
    tail = x >= 8
    x[tail] = 8
    y[tail] = np.linspace(12, 20, np.count_nonzero(tail))
    return np.column_stack((x, y))


def path_2(n):
    x = np.linspace(-20, 14, n)
    y = np.full_like(x, np.nan)
    line = x <= 0
    y[line] = 0
    arc = (0 < x) & (x < 12)
    y[arc] = -np.sqrt(144 - x[arc] ** 2) + 12
    tail = x >= 12
    x[tail] = 12
    y[tail] = np.linspace(12, 25, np.count_nonzero(tail))
    return np.column_stack((x, y))


def path_3(n):
    x = np.linspace(-16, 14, n)
    y = np.full_like(x, np.nan)
    line = x <= -14
    y[line] = -4
    line = (x <= 14) & (x >= -14)
    y[line] = -(4 / 28) * x[line] - 6
    return np.column_stack((x, y))


def path_4(n):
    x = np.linspace(-18, 14, n)
    y = np.full_like(x, np.nan)
    line = x <= -14
    y[line] = -8
    line = (x <= 14) & (x >= -14)
    y[line] = -(4 / 28) * x[line] - 10
    return np.column_stack((x, y))


def path_5(n):
    x = np.linspace(-18, -11, n)
    y = np.full_like(x, np.nan)
    line = x <= -15
    y[line] = -12
    arc = (-15 < x) & (x < -12)
    y[arc] = np.sqrt(9 - (x[arc] + 15) ** 2) - 15
    tail = x >= -12
    x[tail] = -12
    y[tail] = np.linspace(-15, -26, np.count_nonzero(tail))
    return np.column_stack((x, y))


def path_6(n):
    x = np.linspace(-21, 0, n)
    y = np.full_like(x, np.nan)
    line = x <= -14
    y[line] = 8
    arc = (-14 < x) & (x < -4)
    y[arc] = np.sqrt(100 - (x[arc] + 14) ** 2) - 2
    tail = x >= -4
    x[tail] = -4
    y[tail] = np.linspace(-2, -18, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_7(n):
    x = np.linspace(-24, 14, n)
    y = np.full_like(x, np.nan)
    line = x <= -10
    y[line] = 12
    arc = (-10 < x) & (x < 0)
    y[arc] = np.sqrt(100 - (x[arc] + 10) ** 2) + 2
    tail = x >= 0
    x[tail] = 0
    y[tail] = np.linspace(2, -18, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_8(n):
    y = np.linspace(-20, 14, n)
    x = np.full_like(y, np.nan)
    line = y <= -14
    x[line] = 4
    line = (y >= -18) & (y <= 14)
    u = np.linspace(0.0, 1.0, np.count_nonzero(line))[:, None]
    a = np.array([4., -18.])
    b = np.array([0., 6.])
    c = np.array([12., 81.])
    d = np.array([-8., -54.])
    curve = a + b * u + c * u ** 2 + d * u ** 3
    x[line] = curve[:, 0]
    y[line] = curve[:, 1]
    line = y >= 14
    x[line] = 8
    return np.column_stack((x, y))


def path_9(n):
    y = np.linspace(-20, 14, n)
    x = np.full_like(y, np.nan)
    line = y <= -14
    x[line] = 8
    line = (y >= -18) & (y <= 14)
    u = np.linspace(0.0, 1.0, np.count_nonzero(line))[:, None]
    a = np.array([8., -18.])
    b = np.array([0., 6.])
    c = np.array([12., 81.])
    d = np.array([-8., -54.])
    curve = a + b * u + c * u ** 2 + d * u ** 3
    x[line] = curve[:, 0]
    y[line] = curve[:, 1]
    line = y >= 14
    x[line] = 12
    return np.column_stack((x, y))


def path_10(n):
    y = np.linspace(-20, -8, n)
    x = np.full_like(y, np.nan)
    line = y <= -15
    x[line] = 12
    arc = (-15 < y) & (y < -12)
    x[arc] = -np.sqrt(9 - (y[arc] + 15) ** 2) + 15
    tail = y >= -12
    y[tail] = -12
    x[tail] = np.linspace(15, 25, np.count_nonzero(tail))
    return np.column_stack((x, y))


def path_11(n):
    y = np.linspace(-20, 0, n)
    x = np.full_like(y, np.nan)
    line = y <= -14
    x[line] = -8
    arc = (-15 < y) & (y < -4)
    x[arc] = -np.sqrt(144 - (y[arc] + 16) ** 2) + 4
    tail = y >= -4
    y[tail] = -4
    x[tail] = np.linspace(4, 18, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_12(n):
    y = np.linspace(-20, 1, n)
    x = np.full_like(y, np.nan)
    line = y <= -12
    x[line] = -12
    arc = (-12 < y) & (y < 0)
    x[arc] = -np.sqrt(144 - (y[arc] + 12) ** 2)
    tail = y >= 0
    y[tail] = 0
    x[tail] = np.linspace(0, 18, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_13(n):
    x = np.linspace(-16, 19, n)
    y = np.full_like(x, np.nan)
    line = x <= -14
    y[line] = 8
    line = (x <= 14) & (x >= -14)
    y[line] = -(4 / 28) * x[line] + 6
    line = x >= 14
    y[line] = 4
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_14(n):
    x = np.linspace(-16, 19, n)
    y = np.full_like(x, np.nan)
    line = x <= -14
    y[line] = 12
    line = (x <= 14) & (x >= -14)
    y[line] = -(4 / 28) * x[line] + 10
    line = x >= 14
    y[line] = 8
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_15(n):
    y = np.linspace(10, 20, n)
    x = np.full_like(y, np.nan)
    line = y >= 15
    x[line] = 12
    arc = (15 > y) & (y > 12)
    x[arc] = -np.sqrt(9 - (y[arc] - 15) ** 2) + 15
    tail = y <= 12
    y[tail] = 12
    x[tail] = np.linspace(21, 15, np.count_nonzero(tail))
    return np.column_stack((x, y))


def path_16(n):
    y = np.linspace(-11, 20, n)
    x = np.full_like(y, np.nan)
    line = y >= 0
    x[line] = 4
    arc = (0 > y) & (y >= -8)
    x[arc] = -np.sqrt(64 - y[arc] ** 2) + 12
    tail = y <= -8
    y[tail] = -8
    x[tail] = np.linspace(21, 12, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_17(n):
    y = np.linspace(-15, 20, n)
    x = np.full_like(y, np.nan)
    line = y >= 0
    x[line] = 0
    arc = (0 > y) & (y >= -12)
    x[arc] = -np.sqrt(144 - y[arc] ** 2) + 12
    tail = y <= -12
    y[tail] = -12
    x[tail] = np.linspace(21, 12, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


def path_18(n):
    y = np.linspace(20, -16, n)
    x = np.full_like(y, np.nan)
    line = y >= 14
    x[line] = -4
    line = (y >= -14) & (y <= 14)
    x[line] = (1 / 7) * y[line] - 6
    line = y <= -14
    x[line] = -8
    return np.column_stack((x, y))


def path_19(n):
    y = np.linspace(20, -16, n)
    x = np.full_like(y, np.nan)
    line = y >= 14
    x[line] = -8
    line = (y >= -14) & (y <= 14)
    x[line] = (1 / 7) * y[line] - 10
    line = y <= -14
    x[line] = -12
    return np.column_stack((x, y))


def path_20(n):
    x = np.linspace(-30, -10, n)
    y = np.full_like(x, np.nan)
    line = x <= -15
    y[line] = 12
    arc = (-15 < x) & (x < -12)
    y[arc] = -np.sqrt(9 - (x[arc] + 15) ** 2) + 15
    tail = x >= -12
    x[tail] = -12
    y[tail] = np.linspace(15, 20, np.count_nonzero(tail))
    x, y = x[::-1], y[::-1]
    return np.column_stack((x, y))


PATHS = [path_1, path_2, path_3, path_4, path_5, path_6, path_7, path_8, path_9, path_10,
         path_11, path_12, path_13, path_14, path_15, path_16, path_17, path_18, path_19, path_20]


def intersection_paths(n):
    return [path(n) for path in PATHS]
