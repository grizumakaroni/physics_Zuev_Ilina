from math import *

import matplotlib.pyplot as plt
import numpy as np
from tests.analytics import *

from src.draw import plot_binder, plot_scan, plot_snapshots
from src.simulate import *

A = 1.0
seed = 1


print("\nА. Ферромагнетик, кубическая решётка: M(T) для разных размеров")
temps = list(np.round(np.arange(2.0, 7.01, 0.1), 2))
series = []
chi_peaks = []
for size in [8, 12, 16]:
    results = scan_temperature(3, size, A, temps, 4000, 1000, "up", seed)
    T_peak = find_peak(temps, column(results, "chi"))
    C_peak = find_peak(temps, column(results, "C"))
    chi_peaks.append((size, T_peak))
    print(
        f"L = {size}: максимум χ при T = {T_peak:.3f}, максимум C при T = {C_peak:.3f}"
    )
    for r in results:
        if r["T"] in [2.0, 3.0, 4.0, 4.4, 4.5, 4.6, 5.0, 6.0, 7.0]:
            print(
                f"  T = {r['T']:.1f}: <|M|>/N = {r['m_abs']:.4f} ± {r['m_abs_err']:.4f}, E/N = {r['e']:.4f}"
            )
    series.append((f"L = {size}, N = {size**3}", results))
x = list(np.linspace(2.0, 7.0, 300))
mf = []
low = []
for value in x:
    mf.append(m_mean_field(value, A, 3))
    low.append(m_low_3d(value, A) if value <= 3.5 else None)
x_low = []
y_low = []
for i in range(len(x)):
    if low[i] != None:
        x_low.append(x[i])
        y_low.append(low[i])
for T in [2.0, 2.5, 3.0, 3.5]:
    print(f"  разложение при низких T: T = {T}: {m_low_3d(T, A):.4f}")
plot_scan(
    "Ферромагнетик (А): кубическая решётка L*L*L, B = 0",
    "4000 шагов на точку, первые 1000 отброшены; температура в единицах A/k_B",
    series,
    [("m", "среднее поле", x, mf), ("m", "разложение при низких T", x_low, y_low)],
    [
        ("T_c литература", tc_3d),
        ("T_c Бете", tc_bethe(3, A)),
        ("T_c среднее поле", tc_mean_field(3, A)),
    ],
    "docs/ferro_3d.png",
)


print("\nА. Точка перехода: кумулянт Биндера")
temps = list(np.round(np.linspace(4.3, 4.7, 11), 3))
curves = []
for size in [8, 12, 16]:
    results = scan_temperature(3, size, A, temps, 20000, 3000, "up", seed)
    curves.append((f"L = {size}", column(results, "U")))
    print(f"L = {size}: U = " + ", ".join(f"{u:.3f}" for u in column(results, "U")))
crossings = []
for i in range(len(curves)):
    for j in range(i + 1, len(curves)):
        x0 = find_crossing(temps, curves[i][1], curves[j][1])
        crossings.append((f"{curves[i][0]} и {curves[j][0]}", x0))
        print(f"пересечение {curves[i][0]} и {curves[j][0]}: T = {x0:.3f}")
T0 = np.mean([c[1] for c in crossings])
print(
    f"оценка T0 = {T0:.3f} ± {np.std([c[1] for c in crossings], ddof=1):.3f}, литература {tc_3d}"
)
plot_binder(temps, curves, crossings, tc_3d, "docs/binder_3d.png")


print("\nПроверка метода: квадратная решётка и решение Онсагера")
temps = list(np.round(np.arange(1.0, 4.01, 0.1), 2))
series = []
for size in [16, 64]:
    results = scan_temperature(2, size, A, temps, 4000, 1000, "up", seed)
    series.append((f"L = {size}, N = {size**2}", results))
    print(
        f"L = {size}: максимум χ при T = {find_peak(temps, column(results, 'chi')):.3f}"
    )
    for r in results:
        if r["T"] in [1.5, 2.0, 2.2, 2.5, 3.0]:
            print(
                f"  T = {r['T']:.1f}: <|M|>/N = {r['m_abs']:.4f} (Онсагер {m_onsager(r['T'], A):.4f}), "
                f"E/N = {r['e']:.4f} (Онсагер {e_onsager(r['T'], A):.4f})"
            )
x = list(np.linspace(1.0, 4.0, 400))
m_exact = []
e_exact = []
for value in x:
    m_exact.append(m_onsager(value, A))
    e_exact.append(e_onsager(value, A))
plot_scan(
    "Проверка метода: квадратная решётка L*L, B = 0",
    "Штриховые линии — точное решение Онсагера",
    series,
    [("m", "Онсагер", x, m_exact), ("e", "Онсагер", x, e_exact)],
    [("T_c Онсагер", tc_2d(A))],
    "docs/onsager_2d.png",
)


print("\nСостояния решётки и установление равновесия")
pictures = []
for T in [3.5, 4.5, 6.0]:
    steps, M, E, frames = simulate_frames(3, 32, A, T, 2000, 2000, "up", seed)
    pictures.append((f"T = {T:g}, M/N = {M[-1] / 32**3:.3f}", frames[-1]))
relax = []
for T in [4.0, 4.5, 5.0]:
    for state in ["up", "random"]:
        steps, M, E, spins = simulate(3, 16, A, T, 3000, 0, state, seed)
        relax.append((f"T = {T:g}, старт {state}", steps, np.array(M) / 16**3))
plot_snapshots(pictures, relax, 1000, "docs/snapshots.png")

plt.show()
