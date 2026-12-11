from math import *

import numpy as np
from scipy.special import ellipk

__all__ = [
    "e_chain",
    "e_onsager",
    "energy_slow",
    "exact_small",
    "m_low_3d",
    "m_mean_field",
    "m_onsager",
    "tc_2d",
    "tc_3d",
    "tc_bethe",
    "tc_mean_field",
]

# Точные и приближённые теоретические результаты (k_B = 1)

tc_3d = 4.5115  # численно точное значение для простой кубической решётки, A = 1


def tc_2d(A):
    # точное решение Онсагера для квадратной решётки
    return 2 * A / log(1 + sqrt(2))


def tc_mean_field(dim, A):
    # теория среднего поля: T_c = z·A, z = 2·dim соседей
    return 2 * dim * A


def tc_bethe(dim, A):
    # приближение Бете: T_c = 2A / ln(z / (z - 2))
    z = 2 * dim
    return 2 * A / log(z / (z - 2))


def m_onsager(T, A):
    # спонтанная намагниченность 2D (на спин)
    if T >= tc_2d(A):
        return 0.0
    return (1 - sinh(2 * A / T) ** -4) ** 0.125


def e_onsager(T, A):
    # энергия на спин 2D
    K = A / T
    k = 2 * sinh(2 * K) / cosh(2 * K) ** 2
    return -A / tanh(2 * K) * (1 + 2 / pi * (2 * tanh(2 * K) ** 2 - 1) * ellipk(k**2))


def e_chain(T, A):
    # энергия на спин 1D (перехода нет)
    return -A * tanh(A / T)


def m_low_3d(T, A):
    # разложение при низких температурах для кубической решётки, u = exp(-4A/T)
    u = exp(-4 * A / T)
    return 1 - 2 * u**3 - 12 * u**5


def m_mean_field(T, A, dim, m0=1.0):
    # самосогласованное уравнение m = th(zAm/T), m0 — начальное приближение
    z = 2 * dim
    m = m0
    for i in range(100000):
        new = tanh(z * A * m / T)
        if abs(new - m) < 1e-12:
            return new
        m = new
    return m


def energy_slow(spins, A):
    # энергия перебором всех пар соседей (независимо от np.roll)
    shape = spins.shape
    total = 0
    for index in np.ndindex(shape):
        for axis in range(len(shape)):
            other = list(index)
            other[axis] = (other[axis] + 1) % shape[axis]
            total += spins[index] * spins[tuple(other)]
    return -A * total


def exact_small(dim, size, A, T):
    # точные средние по распределению Гиббса перебором всех 2^N состояний
    N = size**dim
    codes = np.arange(2**N)
    bits = (codes[:, None] >> np.arange(N)) & 1
    spins = (2 * bits - 1).reshape((2**N,) + (size,) * dim)
    bonds = np.zeros(2**N)
    for axis in range(dim):
        bonds += (spins * np.roll(spins, 1, axis + 1)).reshape(2**N, N).sum(axis=1)
    M = spins.reshape(2**N, N).sum(axis=1)
    E = -A * bonds
    weight = np.exp(-(E - E.min()) / T)
    Z = weight.sum()
    m_abs = (weight * np.abs(M)).sum() / Z / N
    e = (weight * E).sum() / Z / N
    return m_abs, e
