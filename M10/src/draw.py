# AI generated: этот модуль (визуализация) сгенерирован ИИ.
"""Визуализация модели Изинга: анимация решётки и графики для экспериментов."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

# Палитра: поверхность, чернила и категориальные цвета (порядок фиксирован).
SURFACE = "#fcfcfb"
PAGE = "#f4f3ef"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
VIOLET = "#4a3aa7"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, VIOLET]

# спин вниз — оранжевый, спин вверх — синий
SPIN_MAP = ListedColormap([ORANGE, BLUE])

FPS = 20


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": PAGE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": PAGE,
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK_2,
    })


# ---------------------------------------------------------------- помощники

def _figure_title(fig, title, subtitle=None):
    h = fig.get_figheight()
    fig.text(0.035, 1 - 0.22 / h, title, fontsize=16, fontweight="bold", color=INK, va="top")
    if subtitle:
        fig.text(0.035, 1 - 0.55 / h, subtitle, fontsize=10.5, color=INK_2, va="top")


def _top(fig, inches=1.25):
    return 1 - inches / fig.get_figheight()


def _save(fig, filename):
    if filename:
        fig.savefig(filename, dpi=160, bbox_inches="tight")


def _lattice_axes(ax):
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def _spin_legend(ax):
    handles = [Patch(facecolor=BLUE, label="спин вверх, s = +1"),
               Patch(facecolor=ORANGE, label="спин вниз, s = −1")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2)


def _info(ax, rows):
    y = 0.97
    for label, value in rows:
        ax.text(1.04, y, label, transform=ax.transAxes, fontsize=9, color=MUTED, va="top")
        ax.text(1.04, y - 0.035, value, transform=ax.transAxes, fontsize=10, color=INK,
                va="top", fontweight="bold")
        y -= 0.09


def _theory(ax, x, y, label, color=INK_2, style=(0, (4, 3))):
    ax.plot(x, y, color=color, lw=1.4, ls=style, label=label, zorder=2)


def _tc_line(ax, x, label, color=MUTED, style=(0, (2, 3))):
    ax.axvline(x, color=color, lw=1.1, ls=style, label=label)


def _points(ax, x, y, color, label=None, err=None):
    if err is not None:
        ax.errorbar(x, y, yerr=err, color=color, lw=0, elinewidth=1.0, capsize=0, zorder=3)
    ax.plot(x, y, color=color, lw=1.0, marker="o", ms=4.5, mfc=color, mec=SURFACE, mew=1.0,
            label=label, zorder=4)


# ---------------------------------------------------------------- анимация

def animate_lattice(steps, M, E, frames, every, N, dim, A, T, skip, m_theory=None, e_theory=None):
    """Слева — решётка (для 3D сечение z = 0, для 1D — история цепочки), справа — M(t) и E(t)."""
    setup_style()
    m = np.array(M) / N
    e = np.array(E) / N

    fig = plt.figure(figsize=(14, 7.6))
    names = {1: "цепочка", 2: "квадратная решётка", 3: "кубическая решётка"}
    _figure_title(fig, f"Модель Изинга: {names[dim]}, N = {N}",
                  f"A = {A:g}, T = {T:g} (k_B = 1). Один шаг — попытка перевернуть каждый спин.")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1, 1.35], left=0.035, right=0.975,
                  top=_top(fig, 1.15), bottom=0.08, hspace=0.45, wspace=0.28)
    ax_lat = fig.add_subplot(gs[:, 0])
    ax_m = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, 1], sharex=ax_m)

    _lattice_axes(ax_lat)
    if dim == 1:
        history = np.array(frames)
        if history.shape[1] > 400:
            history = history[:, :400]
        shown = np.full(history.shape, np.nan)
        image = ax_lat.imshow(shown, cmap=SPIN_MAP, vmin=-1, vmax=1, aspect="auto",
                              interpolation="nearest")
        ax_lat.set_title("Цепочка во времени (сверху вниз)")
    else:
        image = ax_lat.imshow(frames[0], cmap=SPIN_MAP, vmin=-1, vmax=1, interpolation="nearest")
        ax_lat.set_title("Сечение z = 0" if dim == 3 else "Решётка")
    _spin_legend(ax_lat)
    clock = ax_lat.text(0.98, 1.02, "", transform=ax_lat.transAxes, ha="right", va="bottom",
                        fontsize=12, color=INK, fontweight="bold", family="monospace")

    for ax in (ax_m, ax_e):
        ax.axvspan(0, skip, color=GRID, alpha=0.6, lw=0)
    ax_m.text(skip / 2, 0.04, "установление\nравновесия", transform=ax_m.get_xaxis_transform(),
              ha="center", fontsize=8.5, color=MUTED)

    ax_m.set_title("Намагниченность на спин")
    ax_m.set_ylabel("M / N")
    ax_m.plot(steps, m, color=BLUE, lw=1.0, alpha=0.18)
    m_line, = ax_m.plot([], [], color=BLUE, lw=1.4, label="Монте-Карло")
    mean = m[skip + 1:].mean()
    ax_m.axhline(mean, color=BLUE, lw=1.0, alpha=0.7, label=f"среднее {mean:.4f}")
    if m_theory is not None:
        ax_m.axhline(m_theory, color=INK_2, lw=1.4, ls=(0, (4, 3)), label=f"теория {m_theory:.4f}")
    ax_m.set_ylim(min(-0.05, m.min() - 0.05), max(0.05, m.max() + 0.05))
    ax_m.legend(loc="best", ncol=3)
    plt.setp(ax_m.get_xticklabels(), visible=False)

    ax_e.set_title("Энергия на спин")
    ax_e.set_ylabel("E / N")
    ax_e.set_xlabel("шаг Монте-Карло")
    ax_e.plot(steps, e, color=ORANGE, lw=1.0, alpha=0.18)
    e_line, = ax_e.plot([], [], color=ORANGE, lw=1.4, label="Монте-Карло")
    mean = e[skip + 1:].mean()
    ax_e.axhline(mean, color=ORANGE, lw=1.0, alpha=0.7, label=f"среднее {mean:.4f}")
    if e_theory is not None:
        ax_e.axhline(e_theory, color=INK_2, lw=1.4, ls=(0, (4, 3)), label=f"теория {e_theory:.4f}")
    ax_e.legend(loc="best", ncol=3)
    ax_e.set_xlim(0, steps[-1])

    def update(n):
        i = min(n * every, len(steps) - 1)
        if dim == 1:
            shown[:n + 1] = history[:n + 1]
            image.set_data(shown)
        else:
            image.set_data(frames[n])
        clock.set_text(f"шаг {steps[i]}")
        m_line.set_data(steps[:i + 1], m[:i + 1])
        e_line.set_data(steps[:i + 1], e[:i + 1])
        return image, clock, m_line, e_line

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / FPS, blit=False, repeat=False)
    plt.show()
    return anim


# ---------------------------------------------------------------- графики экспериментов

def plot_scan(title, subtitle, series, theory, lines, filename=None):
    """series: [(label, results)], theory: [(panel, label, x, y)], lines: [(label, T)].
    Панели: m, e, C, chi."""
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.subplots_adjust(top=_top(fig, 1.2), left=0.07, right=0.98, bottom=0.07, hspace=0.42, wspace=0.2)
    _figure_title(fig, title, subtitle)
    panels = {"m": axes[0, 0], "e": axes[0, 1], "C": axes[1, 0], "chi": axes[1, 1]}
    m_key = "m_abs"
    for n, (label, results) in enumerate(series):
        color = SERIES[n]
        temps = [r["T"] for r in results]
        _points(panels["m"], temps, [r[m_key] for r in results], color, label,
                [r[m_key + "_err"] for r in results])
        _points(panels["e"], temps, [r["e"] for r in results], color)
        _points(panels["C"], temps, [r["C"] for r in results], color)
        _points(panels["chi"], temps, [r["chi"] for r in results], color)
    styles = [(0, (4, 3)), (0, (1, 2)), (0, (6, 2, 1, 2)), "-"]
    used = {}
    for panel, label, x, y in theory:
        k = used.get(panel, 0)
        used[panel] = k + 1
        _theory(panels[panel], x, y, label, INK_2 if k == 0 else MUTED, styles[k % len(styles)])
    line_colors = [MUTED, VIOLET, YELLOW, AQUA]
    for n, (label, x) in enumerate(lines):
        for ax in axes.flat:
            _tc_line(ax, x, f"{label}: {x:.3f}" if ax is axes[0, 0] else None, line_colors[n % 4])

    panels["m"].set_title("Средняя намагниченность ⟨|M|⟩/N")
    panels["m"].set_ylabel("M / N")
    panels["e"].set_title("Средняя энергия ⟨E⟩/N")
    panels["e"].set_ylabel("E / N")
    panels["C"].set_title("Теплоёмкость на спин C/N = (⟨E²⟩ − ⟨E⟩²)/(N T²)")
    panels["C"].set_ylabel("C / N")
    panels["chi"].set_title("Восприимчивость χ = N(⟨m²⟩ − ⟨|m|⟩²)/T")
    panels["chi"].set_ylabel("χ")
    for ax in axes.flat:
        ax.set_xlabel("T")
    panels["m"].legend(loc="lower left")
    if len(panels["e"].get_legend_handles_labels()[0]) > 0:
        panels["e"].legend(loc="lower right")
    _save(fig, filename)


def plot_binder(temps, curves, crossings, tc, filename=None):
    """curves: [(label, U)], crossings: [(label, T)]."""
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(top=_top(fig, 1.15), left=0.09, right=0.97, bottom=0.1)
    _figure_title(fig, "Кумулянт Биндера U = 1 − ⟨m⁴⟩/(3⟨m²⟩²)",
                  "Кривые для разных размеров решётки пересекаются в точке перехода")
    for n, (label, U) in enumerate(curves):
        _points(ax, temps, U, SERIES[n], label)
    _tc_line(ax, tc, f"T_c = {tc} (литература)", INK_2)
    for n, (label, x) in enumerate(crossings):
        ax.plot([x], [0.03 + 0.04 * n], marker="v", ms=9, color=SERIES[n], ls="none",
                transform=ax.get_xaxis_transform(), label=f"пересечение {label}: T = {x:.3f}")
    ax.set_xlabel("T")
    ax.set_ylabel("U")
    ax.legend(loc="upper right")
    _save(fig, filename)


def plot_snapshots(pictures, relax, skip, filename=None):
    """pictures: [(title, image)]; relax: [(label, steps, m)]."""
    setup_style()
    fig = plt.figure(figsize=(14, 9))
    _figure_title(fig, "Состояния решётки и установление равновесия",
                  "Верх: сечение z = 0 кубической решётки 32×32×32 после 2000 шагов. Низ: M(t) для 16×16×16")
    count = len(pictures)
    gs = GridSpec(2, count, figure=fig, left=0.05, right=0.98, top=_top(fig, 1.2), bottom=0.07,
                  hspace=0.3, height_ratios=[1.25, 1])
    for n, (title, image) in enumerate(pictures):
        ax = fig.add_subplot(gs[0, n])
        _lattice_axes(ax)
        ax.imshow(image, cmap=SPIN_MAP, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(title)
    _spin_legend(fig.axes[count // 2])
    ax = fig.add_subplot(gs[1, :])
    for n, (label, steps, m) in enumerate(relax):
        if n % 2 == 0:
            ax.plot(steps, m, color=SERIES[n // 2], lw=1.3, label=label)
        else:
            ax.plot(steps, m, color=SERIES[n // 2], lw=0.8, alpha=0.6, label=label)
    ax.axvspan(0, skip, color=GRID, alpha=0.6, lw=0)
    ax.text(skip / 2, 0.92, "отбрасывается", transform=ax.get_xaxis_transform(), ha="center",
            fontsize=8.5, color=MUTED)
    ax.set_xlabel("шаг Монте-Карло")
    ax.set_ylabel("M / N")
    ax.set_xlim(0, relax[0][1][-1])
    ax.legend(loc="upper right", ncol=3)
    _save(fig, filename)
