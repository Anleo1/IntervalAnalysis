from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog

TOL_TARGET = 1e-5
GRID_SIZE = 1000
OUTPUT_DIR = Path("results_interval_lab3")
OUTPUT_DIR.mkdir(exist_ok=True)


@dataclass
class IntervalSystem:
    name: str
    A_mid: np.ndarray
    A_rad: np.ndarray
    b_mid: np.ndarray
    b_rad: np.ndarray

    @property
    def m(self): return self.A_mid.shape[0]

    @property
    def n(self): return self.A_mid.shape[1]

    def validate(self):
        assert self.A_mid.shape == self.A_rad.shape
        assert self.A_mid.shape[0] == len(self.b_mid) == len(self.b_rad)
        assert np.all(self.A_rad >= 0) and np.all(self.b_rad >= 0)


def make_system(name, A_bounds, b_bounds):
    A_bounds = np.asarray(A_bounds, dtype=float)
    b_bounds = np.asarray(b_bounds, dtype=float)
    A_mid = (A_bounds[..., 0] + A_bounds[..., 1]) / 2
    A_rad = (A_bounds[..., 1] - A_bounds[..., 0]) / 2
    b_mid = (b_bounds[:, 0] + b_bounds[:, 1]) / 2
    b_rad = (b_bounds[:, 1] - b_bounds[:, 0]) / 2
    system = IntervalSystem(name, A_mid, A_rad, b_mid, b_rad)
    system.validate()
    return system


def original_variant10():
    A1 = [[[-2.35, 4.25], [-2.30, 4.30]],
          [[-2.25, 4.35], [-2.10, 4.20]]]
    A2 = A1 + [[[-2.20, 4.40], [-2.45, 4.15]]]
    A3 = A2 + [[[-0.30, 0.30], [-1.95, 4.05]]]
    b1 = [[2.75, 3.15], [2.85, 3.25]]
    b2 = b1 + [[2.90, 3.30]]
    b3 = b2 + [[1.80, 2.20]]
    return [
        make_system("Система 1 (2x2)", A1, b1),
        make_system("Система 2 (3x2)", A2, b2),
        make_system("Система 3 (4x2)", A3, b3),
    ]


def tol_value(x, sys: IntervalSystem):
    x = np.asarray(x, dtype=float)
    residual = np.abs(sys.b_mid - sys.A_mid @ x)
    uncertainty_penalty = sys.A_rad @ np.abs(x)
    return float(np.min(sys.b_rad - residual - uncertainty_penalty))


def maximize_tol(sys: IntervalSystem):
    m, n = sys.A_mid.shape
    N = n + n + m + 1
    t_idx = N - 1
    c = np.zeros(N)
    c[t_idx] = -1.0
    A_ub, b_ub = [], []

    for j in range(n):
        row = np.zeros(N);
        row[j] = 1.0;
        row[n + j] = -1.0
        A_ub.append(row);
        b_ub.append(0.0)
        row = np.zeros(N);
        row[j] = -1.0;
        row[n + j] = -1.0
        A_ub.append(row);
        b_ub.append(0.0)

    for i in range(m):
        q_idx = 2 * n + i
        row = np.zeros(N);
        row[:n] = sys.A_mid[i];
        row[q_idx] = -1.0
        A_ub.append(row);
        b_ub.append(sys.b_mid[i])
        row = np.zeros(N);
        row[:n] = -sys.A_mid[i];
        row[q_idx] = -1.0
        A_ub.append(row);
        b_ub.append(-sys.b_mid[i])
        row = np.zeros(N);
        row[n:2 * n] = sys.A_rad[i];
        row[q_idx] = 1.0;
        row[t_idx] = 1.0
        A_ub.append(row);
        b_ub.append(sys.b_rad[i])

    bounds = [(None, None)] * n + [(0, None)] * n + [(0, None)] * m + [(None, None)]
    result = linprog(c, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub), bounds=bounds, method="highs")

    if not result.success:
        raise RuntimeError(f"LP не решена для {sys.name}: {result.message}")
    return float(result.x[t_idx]), result.x[:n]


def replace_radii(sys, A_rad=None, b_rad=None, suffix=""):
    return IntervalSystem(sys.name + suffix, sys.A_mid.copy(),
                          sys.A_rad.copy() if A_rad is None else np.asarray(A_rad, dtype=float).copy(),
                          sys.b_mid.copy(),
                          sys.b_rad.copy() if b_rad is None else np.asarray(b_rad, dtype=float).copy())


def b_correction(sys, target=TOL_TARGET):
    t0, _ = maximize_tol(sys)
    delta = max(0.0, target - t0)
    corrected = replace_radii(sys, b_rad=sys.b_rad + delta, suffix=" — b-коррекция")
    t, x = maximize_tol(corrected)
    return corrected, {"delta_b": delta, "delta_A": 0.0, "max_tol": t, "argmax": x}


def A_correction(sys, target=TOL_TARGET):
    t0, _ = maximize_tol(sys)
    if t0 >= target:
        return replace_radii(sys, suffix=" — A-коррекция"), {"delta_A": 0.0, "delta_b": 0.0, "max_tol": t0,
                                                             "argmax": maximize_tol(sys)[1]}
    upper = float(np.max(sys.A_rad))
    left, right = 0.0, upper
    for _ in range(45):
        mid = (left + right) / 2
        candidate = replace_radii(sys, A_rad=np.maximum(sys.A_rad - mid, 0.0))
        t, _ = maximize_tol(candidate)
        if t >= target:
            right = mid
        else:
            left = mid
    delta = right
    corrected = replace_radii(sys, A_rad=np.maximum(sys.A_rad - delta, 0.0), suffix=" — A-коррекция")
    t, x = maximize_tol(corrected)
    return corrected, {"delta_A": delta, "delta_b": 0.0, "max_tol": t, "argmax": x}


def Ab_correction(sys, target=TOL_TARGET, grid_points=101):
    a_scale = max(float(np.max(sys.A_rad)), 1e-12)
    b_scale = max(float(np.mean(sys.b_rad)), 1e-12)
    best = None
    for dA in np.linspace(0.0, a_scale, grid_points):
        new_A_rad = np.maximum(sys.A_rad - dA, 0.0)
        stage_A = replace_radii(sys, A_rad=new_A_rad)
        t_after_A, _ = maximize_tol(stage_A)
        dB = max(0.0, target - t_after_A)
        objective = (dA / a_scale) ** 2 + (dB / b_scale) ** 2
        if best is None or objective < best[0]:
            best = (objective, float(dA), float(dB))
    objective, dA, dB = best
    corrected = replace_radii(sys, A_rad=np.maximum(sys.A_rad - dA, 0.0), b_rad=sys.b_rad + dB,
                              suffix=" — Ab-коррекция")
    t, x = maximize_tol(corrected)
    return corrected, {"delta_A": dA, "delta_b": dB, "objective": objective, "max_tol": t, "argmax": x}


def solve_four_cases(sys):
    original_t, original_x = maximize_tol(sys)
    cases = [("Оригинал", sys, {"max_tol": original_t, "argmax": original_x, "delta_A": 0.0, "delta_b": 0.0})]
    bsys, binfo = b_correction(sys)
    Asys, Ainfo = A_correction(sys)
    Absys, Abinfo = Ab_correction(sys)
    cases.extend([
        ("b-коррекция", bsys, binfo),
        ("A-коррекция", Asys, Ainfo),
        ("Ab-коррекция", Absys, Abinfo),
    ])
    return cases


def tol_grid(sys, xlim, ylim, size=GRID_SIZE):
    xs = np.linspace(*xlim, size)
    ys = np.linspace(*ylim, size)
    X, Y = np.meshgrid(xs, ys)
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    residual = np.abs(sys.b_mid[None, :] - points @ sys.A_mid.T)
    penalty = np.abs(points) @ sys.A_rad.T
    Z = np.min(sys.b_rad[None, :] - residual - penalty, axis=1)
    return X, Y, Z.reshape(X.shape)


def plot_case(ax, sys, title, xlim, ylim):
    X, Y, Z = tol_grid(sys, xlim, ylim)
    levels = np.linspace(float(np.min(Z)), float(np.max(Z)), 30)
    if np.min(Z) == np.max(Z): levels = 30
    cf = ax.contourf(X, Y, Z, levels=levels, cmap="RdYlGn", alpha=0.8)

    if np.min(Z) <= 0 <= np.max(Z):
        ax.contour(X, Y, Z, levels=[0], colors="navy", linewidths=2.0, linestyles="--")
    if np.max(Z) >= 0:
        ax.contourf(X, Y, Z, levels=[0, max(float(np.max(Z)), 1e-12)], colors=["#54B8E8"], alpha=0.4)

    t, x = maximize_tol(sys)
    ax.plot(x[0], x[1], marker="*", color="red", markersize=13, markeredgecolor="black", label=f"max Tol={t:.6f}")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("$x_1$");
    ax.set_ylabel("$x_2$")
    ax.grid(alpha=0.22)
    ax.set_xlim(xlim);
    ax.set_ylim(ylim)
    ax.legend(loc="best", fontsize=9)


def plot_four_panel(cases, path, title):
    points = np.array([info["argmax"] for _, _, info in cases])
    xmin, xmax = float(np.min(points[:, 0])), float(np.max(points[:, 0]))
    ymin, ymax = float(np.min(points[:, 1])), float(np.max(points[:, 1]))
    xpad = max(2.0, 0.35 * (xmax - xmin + 1.0))
    ypad = max(2.0, 0.35 * (ymax - ymin + 1.0))
    xlim = (xmin - xpad, xmax + xpad)
    ylim = (ymin - ypad, ymax + ypad)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (label, system, info) in zip(axes.ravel(), cases):
        plot_case(ax, system, label, xlim, ylim)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()


def print_system_table(k, sys, cases):
    """Выводит красивые таблицы для отчёта в консоль."""
    print(f"\n")
    print(f"Система {k} ({sys.name})")

    # Пункт А
    orig_info = cases[0][2]
    print(f"Оригинальная система:")
    print(f"  max Tol = {orig_info['max_tol']:.6f}")
    print(f"  argmax x = ({orig_info['argmax'][0]:.4f}, {orig_info['argmax'][1]:.4f})")
    status = "НЕПУСТО" if orig_info['max_tol'] >= 0 else "ПУСТО"
    print(f"  Статус: {status}\n")

    # Пункты B и C
    print(f"Коррекции:")
    print(f"  {'Метод':<15} | {'delta_b':<10} | {'delta_A':<10} | {'max Tol':<12} | {'argmax (x1, x2)':<20}")
    print(f"  {'-' * 15}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 12}-+-{'-' * 20}")

    for label, _, info in cases[1:]:  # Пропускаем оригинал
        db = info.get('delta_b', 0.0)
        da = info.get('delta_A', 0.0)
        t = info['max_tol']
        x1, x2 = info['argmax']
        print(f"  {label:<15} | {db:<10.4f} | {da:<10.4f} | {t:<12.6f} | ({x1:.4f}, {x2:.4f})")

    # Пункт C (относительные искажения)
    print(f"\nОтносительное искажение (в % от исходного радиуса):")
    b_scale = np.mean(sys.b_rad)
    a_scale = np.max(sys.A_rad)

    for label, _, info in cases[1:]:
        db = info.get('delta_b', 0.0)
        da = info.get('delta_A', 0.0)
        rel_b = (db / b_scale) * 100 if b_scale > 0 else 0
        rel_a = (da / a_scale) * 100 if a_scale > 0 else 0
        rel_Ab = np.hypot(rel_a, rel_b)
        print(f"  {label:<15}: b-искажение = {rel_b:>8.2f}%, A-искажение = {rel_a:>8.2f}%, "
            f"общее Ab-искажение = {rel_Ab:>8.2f}%")
    print()


def write_results_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def run_all():
    all_rows = []
    variant_systems = original_variant10()

    for k, sys in enumerate(variant_systems, start=1):
        cases = solve_four_cases(sys)

        print_system_table(k, sys, cases)

        plot_four_panel(cases, OUTPUT_DIR / f"variant10_system{k}.png",
                        f"Система {k}: оригинал и три коррекции")

        # Сохранение в CSV
        for label, corrected, info in cases:
            t, x = maximize_tol(corrected)
            row = {
                "Система": sys.name,
                "Случай": label,
                "maxTol": f"{t:.6f}",
                "argmax_x1": f"{x[0]:.6f}",
                "argmax_x2": f"{x[1]:.6f}",
                "delta_A": f"{info.get('delta_A', 0.0):.6f}",
                "delta_b": f"{info.get('delta_b', 0.0):.6f}",
                "Непусто": "да" if t >= -1e-8 else "нет",
            }
            all_rows.append(row)

    write_results_csv(all_rows, OUTPUT_DIR / "results.csv")
    print(f"Все графики сохранены в {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run_all()
