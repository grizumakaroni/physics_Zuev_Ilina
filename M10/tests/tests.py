import numpy as np
from src.simulate import (
    averages,
    column,
    energy,
    find_crossing,
    find_peak,
    make_spins,
    scan_temperature,
    simulate,
)

from tests.analytics import (
    e_chain,
    e_onsager,
    energy_slow,
    exact_small,
    m_low_3d,
    m_onsager,
    tc_3d,
)

total = 0
passed = 0


def check(name, got, expected, max_diff):
    global total, passed
    total += 1
    diff = abs(got - expected)
    if diff <= max_diff:
        passed += 1
    status = "ОК" if diff <= max_diff else "ОШИБКА"
    print(f"  [{status}] {name} {got:>10.6f} {expected:>10.6f} {diff:>10.2e}")


def check_error(name, dim, size, A, T, sweeps, skip, start="up"):
    global total, passed
    total += 1
    try:
        simulate(dim, size, A, T, sweeps, skip, start)
        status = "ОШИБКА"
    except ValueError:
        passed += 1
        status = "ОК"
    print(f"  [{status}] {name}")


def test_energy():
    print("\nэнергия: основное состояние и перебор пар соседей")
    rng = np.random.default_rng(1)
    check(
        "1D все вверх, E/N", energy(make_spins(1, 8, "up", rng), 1.0) / 8, -1.0, 1e-12
    )
    check(
        "2D все вверх, E/N", energy(make_spins(2, 8, "up", rng), 1.0) / 64, -2.0, 1e-12
    )
    check(
        "3D все вниз, E/N",
        energy(make_spins(3, 8, "down", rng), 1.0) / 512,
        -3.0,
        1e-12,
    )
    for dim, size in [(1, 10), (2, 6), (3, 4)]:
        spins = make_spins(dim, size, "random", rng)
        check(
            f"{dim}D случайное состояние",
            energy(spins, 1.3),
            energy_slow(spins, 1.3),
            1e-9,
        )


def test_chain_energy(T):
    print(f"\nцепочка: T = {T}, N = 2000")
    steps, M, E, spins = simulate(1, 2000, 1.0, T, 4000, 500, "up", 6)
    result = averages(M, E, 2000, T, 500)
    check("E/N", result["e"], e_chain(T, 1.0), 3e-3)


def test_exact(T):
    print(f"\nрешётка 4x4, полный перебор 2^16 состояний: T = {T}")
    m_abs, e = exact_small(2, 4, 1.0, T)
    steps, M, E, spins = simulate(2, 4, 1.0, T, 50000, 1000, "up", 7)
    result = averages(M, E, 16, T, 1000)
    check("<|M|>/N", result["m_abs"], m_abs, 5e-3)
    check("E/N", result["e"], e, 1e-2)


def test_onsager(T):
    print(f"\n2D решётка 64x64 (Онсагер): T = {T}")
    result = scan_temperature(2, 64, 1.0, [T], 4000, 500, "up", 8)[0]
    if T < 2.269:
        check("<|M|>/N", result["m_abs"], m_onsager(T, 1.0), 5e-3)
    check("E/N", result["e"], e_onsager(T, 1.0), 5e-3)


def test_low_3d(T):
    print(f"\n3D решётка 12x12x12, низкие температуры: T = {T}")
    result = scan_temperature(3, 12, 1.0, [T], 3000, 500, "up", 9)[0]
    check("<|M|>/N", result["m_abs"], m_low_3d(T, 1.0), 2e-3)


def test_high_3d(T):
    print(f"\n3D решётка 12x12x12, высокая температура: T = {T}")
    result = scan_temperature(3, 12, 1.0, [T], 3000, 500, "up", 10)[0]
    check("<M>/N", result["m"], 0.0, 1e-2)


def test_symmetry():
    print("\nсимметрия: все спины -> -все спины")
    steps, M1, E1, spins = simulate(3, 8, 1.0, 5.0, 200, 0, "up", 11)
    steps, M2, E2, spins = simulate(3, 8, 1.0, 5.0, 200, 0, "down", 11)
    check("M + M' (все шаги)", max(abs(np.array(M1) + np.array(M2))), 0.0, 0)
    check("E - E' (все шаги)", max(abs(np.array(E1) - np.array(E2))), 0.0, 1e-9)


def test_transition():
    print("\n3D переход: пересечение кумулянтов Биндера L = 8 и L = 12")
    temps = list(np.linspace(4.3, 4.7, 9))
    U8 = column(scan_temperature(3, 8, 1.0, temps, 12000, 2000, "up", 12), "U")
    U12 = column(scan_temperature(3, 12, 1.0, temps, 12000, 2000, "up", 13), "U")
    check("T0 по Биндеру", find_crossing(temps, U8, U12), tc_3d, 0.05)


def test_helpers():
    print("\nвспомогательные функции")
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = []
    for value in x:
        y.append(-((value - 3.3) ** 2))
    check("вершина параболы", find_peak(x, y), 3.3, 1e-12)
    check("пересечение прямых", find_crossing(x, x, [2.5] * 5), 2.5, 1e-12)


test_energy()
test_helpers()

test_chain_energy(1.0)
test_chain_energy(2.0)

test_exact(2.0)
test_exact(3.0)

test_onsager(1.5)
test_onsager(2.0)
test_onsager(3.0)

test_low_3d(2.0)
test_low_3d(2.5)
test_high_3d(10.0)
test_symmetry()
test_transition()

print("\nнедопустимые параметры")
check_error("размерность 4", 4, 8, 1.0, 4.0, 10, 0)
check_error("нечётный размер", 3, 7, 1.0, 4.0, 10, 0)
check_error("размер 2", 2, 2, 1.0, 4.0, 10, 0)
check_error("слишком много спинов", 3, 102, 1.0, 4.0, 10, 0)
check_error("A = 0", 3, 8, 0.0, 4.0, 10, 0)
check_error("A < 0", 3, 8, -1.0, 4.0, 10, 0)
check_error("A > 100", 3, 8, 101.0, 4.0, 10, 0)
check_error("T = 0", 3, 8, 1.0, 0.0, 10, 0)
check_error("T > 1000", 3, 8, 1.0, 1001.0, 10, 0)
check_error("sweeps = 0", 3, 8, 1.0, 4.0, 0, 0)
check_error("skip = sweeps", 3, 8, 1.0, 4.0, 10, 10)
check_error("skip < 0", 3, 8, 1.0, 4.0, 10, -1)
check_error("неизвестный старт", 3, 8, 1.0, 4.0, 10, 0, "left")

print(f"\n{passed} / {total}")
