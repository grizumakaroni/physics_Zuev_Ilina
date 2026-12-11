import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from math import *

import matplotlib.pyplot as plt
import numpy as np
from tests.analytics import *

from src.draw import animate_lattice, plot_scan
from src.simulate import *


def theory(dim, A, T):
    # теоретические M/N и E/N, если для этого случая есть точное решение
    if dim == 1:
        return None, e_chain(T, A)
    if dim == 2:
        return m_onsager(T, A), e_onsager(T, A)
    return None, None


def main():
    # Решётка
    dim = 3  # размерность: 1 - цепочка, 2 - квадратная, 3 - кубическая (задача)
    size = 16  # число спинов вдоль ребра (чётное), всего N = size^dim

    # Энергия E = -A * сумма по соседям s_i s_j
    A = 1.0  # энергия связи, A > 0

    # Термостат, k_B = 1, температура в единицах энергии
    T = 4.0  # температура для mode = 1

    # Монте-Карло
    sweeps = 4000  # число шагов (шаг - попытка перевернуть каждый спин)
    skip = 1000  # первые шаги на установление равновесия, не усредняются
    start = "up"  # начальное состояние: up, down, random
    seed = 1  # зерно генератора случайных чисел (None - каждый раз разное)

    # Скан по температуре (mode = 2)
    T_from = 2.0
    T_to = 7.0
    T_count = 26

    mode = 1  # 1 - одна температура с анимацией, 2 - скан M(T) и поиск T0

    if mode != 1 and mode != 2:
        raise ValueError("mode должен быть 1 или 2")
    check_params(dim, size, A, T, sweeps, skip)
    N = size**dim
    print(f"N = {N} спинов, A = {A}")
    print(
        f"T_c: среднее поле {tc_mean_field(dim, A):.4f}, приближение Бете {tc_bethe(dim, A):.4f}"
    )
    if dim == 2:
        print(f"T_c точно (Онсагер) {tc_2d(A):.4f}")
    if dim == 3:
        print(f"T_c (литература) {tc_3d * A:.4f}")

    if mode == 1:
        every = max(1, sweeps // 300)
        steps, M, E, frames = simulate_frames(dim, size, A, T, sweeps, every, start, seed)
        result = averages(M, E, N, T, skip)
        m_th, e_th = theory(dim, A, T)
        print(
            f"T = {T}: <M>/N = {result['m']:.4f} ± {result['m_err']:.4f}, "
            f"<|M|>/N = {result['m_abs']:.4f} ± {result['m_abs_err']:.4f}"
        )
        print(
            f"<E>/N = {result['e']:.4f} ± {result['e_err']:.4f}, C/N = {result['C']:.4f}, chi = {result['chi']:.4f}"
        )
        if m_th != None:
            print(f"теория: M/N = {m_th:.4f}")
        if e_th != None:
            print(f"теория: E/N = {e_th:.4f}")
        animate_lattice(steps, M, E, frames, every, N, dim, A, T, skip, m_th, e_th)

    if mode == 2:
        temps = list(np.linspace(T_from, T_to, T_count))
        results = scan_temperature(dim, size, A, temps, sweeps, skip, start, seed)
        for r in results:
            print(
                f"T = {r['T']:.3f}: <|M|>/N = {r['m_abs']:.4f}, E/N = {r['e']:.4f}, "
                f"C/N = {r['C']:.4f}, chi = {r['chi']:.4f}, U = {r['U']:.4f}"
            )
        x = list(np.linspace(T_from, T_to, 300))
        mf = []
        for value in x:
            mf.append(m_mean_field(value, A, dim))
        curves = [("m", "среднее поле", x, mf)]
        lines = [("T_c среднего поля", tc_mean_field(dim, A))]
        m_th, e_th = theory(dim, A, x[0])
        if m_th != None or e_th != None:
            m_list = []
            e_list = []
            for value in x:
                m_th, e_th = theory(dim, A, value)
                m_list.append(m_th)
                e_list.append(e_th)
            if m_list[0] != None:
                curves.append(("m", "точное решение", x, m_list))
            if e_list[0] != None:
                curves.append(("e", "точное решение", x, e_list))
        T0 = find_peak(temps, column(results, "chi"))
        print(f"максимум восприимчивости при T = {T0:.3f}")
        lines.append(("максимум χ", T0))
        if dim == 2:
            lines.append(("T_c Онсагер", tc_2d(A)))
        if dim == 3:
            lines.append(("T_c литература", tc_3d * A))
        plot_scan(
            f"Скан по температуре: dim = {dim}, N = {N}, A = {A:g}",
            f"{sweeps} шагов на точку, первые {skip} отброшены; точки — Монте-Карло",
            [(f"N = {N}", results)],
            curves,
            lines,
        )
        plt.show()


if __name__ == "__main__":
    main()
