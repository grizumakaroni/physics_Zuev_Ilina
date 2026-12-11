from math import *

import numpy as np

__all__ = [
    "averages",
    "block_error",
    "check_params",
    "column",
    "energy",
    "find_crossing",
    "find_peak",
    "magnetization",
    "make_masks",
    "make_spins",
    "neighbours",
    "picture",
    "scan_temperature",
    "simulate",
    "simulate_frames",
    "sweep",
]

# Единицы: k_B = 1, энергия измеряется в тех же единицах, что A,
# температура T — в единицах энергии (T = k_B·T).
# E = -A * сумма по соседям s_i s_j


def check_params(dim, size, A, T, sweeps, skip):
    if dim != 1 and dim != 2 and dim != 3:
        raise ValueError("размерность решётки должна быть 1, 2 или 3")
    if size != int(size) or size < 4 or size % 2 != 0:
        raise ValueError("размер решётки должен быть чётным целым числом не меньше 4")
    if size**dim > 10**6:
        raise ValueError("слишком много спинов, максимум 10^6")
    if A <= 0 or A > 100:
        raise ValueError("энергия связи A должна быть больше 0 и не больше 100")
    if T <= 0 or T > 1000:
        raise ValueError("температура должна быть от 0 до 1000")
    if sweeps != int(sweeps) or sweeps < 1:
        raise ValueError("число шагов Монте-Карло должно быть целым и больше 0")
    if skip != int(skip) or skip < 0 or skip >= sweeps:
        raise ValueError("число пропускаемых шагов должно быть от 0 до sweeps - 1")
    if sweeps * size**dim > 2 * 10**9:
        raise ValueError("слишком долгий расчёт, нужно уменьшить sweeps или размер")


def make_spins(dim, size, start, rng):
    shape = (size,) * dim
    if start == "up":
        return np.ones(shape, dtype=np.int8)
    if start == "down":
        return -np.ones(shape, dtype=np.int8)
    if start == "random":
        return rng.choice(np.array([-1, 1], dtype=np.int8), size=shape)
    raise ValueError("начальное состояние: up, down или random")


def make_masks(dim, size):
    # шахматная раскраска, у спина одного цвета все соседи другого цвета
    index = np.indices((size,) * dim).sum(axis=0)
    return [index % 2 == 0, index % 2 == 1]


def neighbours(spins):
    total = np.zeros(spins.shape, dtype=np.int32)
    for axis in range(spins.ndim):
        total += np.roll(spins, 1, axis)
        total += np.roll(spins, -1, axis)
    return total


def sweep(spins, A, T, masks, rng):
    # один шаг Монте-Карло: попытка перевернуть каждый спин (Метрополис)
    for mask in masks:
        dE = 2 * A * spins * neighbours(spins)
        chance = np.exp(-np.maximum(dE, 0) / T)
        flip = mask & (rng.random(spins.shape) < chance)
        spins[flip] *= -1


def magnetization(spins):
    return int(spins.sum(dtype=np.int64))


def energy(spins, A):
    bonds = 0
    for axis in range(spins.ndim):
        bonds += int((spins * np.roll(spins, 1, axis)).sum(dtype=np.int64))
    return -A * bonds


def simulate(dim, size, A, T, sweeps, skip=0, start="up", seed=None, spins=None):
    # возвращает номера шагов, M и E после каждого шага и начальное состояние
    check_params(dim, size, A, T, sweeps, skip)
    rng = np.random.default_rng(seed)
    if spins is None:
        spins = make_spins(dim, size, start, rng)
    masks = make_masks(dim, size)

    steps = [0]
    M = [magnetization(spins)]
    E = [energy(spins, A)]
    for i in range(sweeps):
        sweep(spins, A, T, masks, rng)
        steps.append(i + 1)
        M.append(magnetization(spins))
        E.append(energy(spins, A))
    return steps, M, E, spins


def picture(spins):
    # что рисовать: 1D — цепочка, 2D — вся решётка, 3D — сечение z = 0
    if spins.ndim == 3:
        return spins[:, :, 0].copy()
    return spins.copy()


def simulate_frames(dim, size, A, T, sweeps, every, start="up", seed=None):
    # как simulate, но дополнительно сохраняет картинку решётки каждые every шагов
    check_params(dim, size, A, T, sweeps, 0)
    rng = np.random.default_rng(seed)
    spins = make_spins(dim, size, start, rng)
    masks = make_masks(dim, size)
    steps = [0]
    M = [magnetization(spins)]
    E = [energy(spins, A)]
    frames = [picture(spins)]
    for i in range(sweeps):
        sweep(spins, A, T, masks, rng)
        steps.append(i + 1)
        M.append(magnetization(spins))
        E.append(energy(spins, A))
        if (i + 1) % every == 0:
            frames.append(picture(spins))
    return steps, M, E, frames


def averages(M, E, N, T, skip):
    # средние по равновесной части ряда (после skip шагов)
    m = np.array(M[skip + 1 :], dtype=float) / N
    e = np.array(E[skip + 1 :], dtype=float) / N
    result = {}
    result["m"] = m.mean()
    result["m_abs"] = np.abs(m).mean()
    result["m_err"] = block_error(m)
    result["m_abs_err"] = block_error(np.abs(m))
    result["e"] = e.mean()
    result["e_err"] = block_error(e)
    result["chi"] = N * ((m**2).mean() - np.abs(m).mean() ** 2) / T
    result["C"] = N * ((e**2).mean() - e.mean() ** 2) / T**2
    result["U"] = 1 - (m**4).mean() / (3 * (m**2).mean() ** 2)
    return result


def block_error(values, blocks=10):
    # погрешность среднего по блокам, учитывает корреляцию соседних шагов
    n = len(values) // blocks
    if n == 0:
        return 0.0
    means = []
    for i in range(blocks):
        means.append(values[i * n : (i + 1) * n].mean())
    return float(np.std(means, ddof=1) / sqrt(blocks))


def scan_temperature(dim, size, A, temps, sweeps, skip, start="up", seed=None):
    # температуры проходим по порядку, следующая стартует с конфигурации предыдущей
    rng = np.random.default_rng(seed)
    N = size**dim
    spins = None
    results = []
    for T in temps:
        steps, M, E, spins = simulate(dim, size, A, T, sweeps, skip, start, rng, spins)
        result = averages(M, E, N, T, skip)
        result["T"] = T
        results.append(result)
    return results


def column(results, key):
    values = []
    for result in results:
        values.append(result[key])
    return values


def find_peak(x, y):
    # максимум по трём ближайшим точкам через параболу
    i = int(np.argmax(y))
    if i == 0 or i == len(y) - 1:
        return x[i]
    x1, x2, x3 = x[i - 1], x[i], x[i + 1]
    y1, y2, y3 = y[i - 1], y[i], y[i + 1]
    top = (x2 - x1) ** 2 * (y2 - y3) - (x2 - x3) ** 2 * (y2 - y1)
    bottom = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
    if bottom == 0:
        return x2
    return x2 - top / (2 * bottom)


def find_crossing(x, y1, y2):
    # точка пересечения двух кривых (линейная интерполяция разности)
    crossings = []
    for i in range(1, len(x)):
        d1 = y1[i - 1] - y2[i - 1]
        d2 = y1[i] - y2[i]
        if d1 == 0:
            crossings.append(x[i - 1])
        elif d1 * d2 < 0:
            crossings.append(x[i - 1] + d1 / (d1 - d2) * (x[i] - x[i - 1]))
    if len(crossings) == 0:
        return None
    return float(np.mean(crossings))
