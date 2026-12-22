"""Regenerate Figures 1 to 5 as vector PDF files.

Figures 1, 2, 4 and 5 use the files in results/. Fig. 3 needs the paths written by scripts/run_trajectories.py --data-root DATA, because
reference positions of the primary rig are not redistributed. It is skipped if that file does not exist."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

import _path  # noqa: F401
from wristgap_ba import analysis as A, cli, gate, paths

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, GRAY = "#191919", "#666666", "#e4e4e4", "#8a8a8a"
DATASETS = dict(umi="UMI", trumi="TRUMI", euroc="EuRoC", tumvi="TUM-VI")
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#9c9c9c", "axes.spines.top": False, "axes.spines.right": False,
         "pdf.fonttype": 42, "axes.titlesize": 8.5, "axes.titleweight": "bold"}
GRID_STYLE = {"axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
              "axes.axisbelow": True, "legend.frameon": False, "axes.linewidth": .7}


def method(results):
    f = plt.figure(figsize=(7.4, 3.35))
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 45)
    a.axis("off")

    def box(x, y, w, h, text, face="#eef4fc", edge=BLUE):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.7", fc=face, ec=edge, lw=1))
        a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.4, color=INK)

    def arrow(x0, y0, x1, y1, **kw):
        a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, **kw))

    title = lambda x, y, s: a.text(x, y, s, fontsize=8.5, fontweight="bold", color=INK)
    green = dict(face="#e8f8f4", edge=GREEN)
    title(1, 42.3, "(a) Sensors and frames")
    ys = [35.5, 28.5, 21.5, 14.5]
    for y, s in zip(ys, ["Head stereo pair\n(world frame, drifts slowly)", "Gripper cube\n(reference pose of the gripper)",
                         "Wrist fisheye camera\n+ 300 Hz IMU, finger tags", "Cube on the other gripper\n(seen in some wrist frames)"]):
        box(1, y, 27, 5.2, s)
    for i, s in enumerate(("tracks", r"$t_{gc},\,R_{gc}$", "cross-hand PnP")):
        a.plot([9, 9], [ys[i], ys[i + 1] + 5.2], color=INK, lw=1)
        a.text(10.2, ys[i] - .95, s, fontsize=6.8, color=MUTED, va="center")
    title(33, 42.3, "(b) Masked-gap test")
    box(33, 33.5, 17, 6, "flank, up to 4 s\nposes available")
    box(50.6, 33.5, 29, 6, "gap, 5 s (150 frames)\nposes removed before calibration", face="#fdeee5", edge=ORANGE)
    box(80.2, 33.5, 18.8, 6, "flank, up to 4 s\nposes available")
    a.text(65, 31.2, "error scored here, in the world frame, with no alignment afterwards", ha="center", fontsize=7, color=MUTED)
    title(33, 26.6, "(c) Pipeline")
    w = 14.9
    xs = [33 + i * (w + 1.9) for i in range(4)]
    for x, s, component in zip(xs, ["Calibrate on\nframes outside\nthe gap", "Track features\nbehind the\nfinger-tag mask", "Two-sided\nvisual-inertial\nsmoothing",
                                    "Re-estimate the\ninertial weight\n(3 updates)"], (0, 1, 0, 0)):
        box(x, 15.5, w, 8.6, s, **(green if component else {}))
    for x in xs[:3]:
        arrow(x + w, 19.8, x + w + 1.9, 19.8, shrinkA=0, shrinkB=0)
    arrow(xs[3] + 3, 15.5, xs[2] + w - 3, 15.5, connectionstyle="arc3,rad=-.45")
    a.text((xs[2] + xs[3] + w) / 2, 11.3, "repeat", ha="center", fontsize=7, color=MUTED)
    box(33, 4, 26, 5.6, "Cross-hand calibration\nrefines $t_{gc}$ outside the gap", **green)
    box(62.5, 4, 36, 5.6, "Cube anchors\nweak position constraints inside the gap", **green)
    arrow(38, 9.6, 38, 15.5, shrinkA=0, shrinkB=0)
    arrow(72, 9.6, 72, 15.5, shrinkA=0, shrinkB=0)
    a.text(1, 6.6, "Green: the three front-end\ncomponents under test", fontsize=7.4, color=INK, va="center")
    return f


def component_effects(results):
    T = A.frontends(results / "frontend_errors.csv")
    sets = {"development": "Development, 5 s", "holdout": "Holdout, 5 s", "pooled": "Pooled, 5 s", "new_1s": "New gaps, 1 s"}
    names = dict(mask="mask", t_gc=r"$t_{gc}$", cube="cube", full="full vs baseline")
    step = dict(mask="+ finger-tag mask", t_gc=r"+ cross-hand $t_{gc}$", cube="+ cube anchors")
    rows, sections, y = [], [], 0
    for title, group in (("Ladder step", A.LADDER), ("Leave-one-in", A.ADDED), ("Leave-one-out from full", A.REMOVED)):
        y -= 1.5
        sections.append((y + .85, title))
        for n, a, b in group:
            rows.append((y, step.get(n, names[n]) if group is A.LADDER else names[n], a, b))
            y -= 1
    f, ax = plt.subplots(1, 4, figsize=(7.4, 3.9), sharey=True, layout="constrained")
    for a, (s, title) in zip(ax, sets.items()):
        for yy, _, v, w in rows:
            c = A.compare_frontends(T, s, v, w)
            color = BLUE if c["supported"] else ORANGE if c["harmful"] else GRAY
            a.plot(c["ci_time"], [yy - .27] * 2, color=color, lw=1.1, solid_capstyle="butt")
            a.plot(c["ci"], [yy] * 2, color=color, lw=3.4, solid_capstyle="butt")
            a.plot(c["diff"], yy, "o", ms=6, color=color, mec="white", mew=1)
        a.axvline(0, color=INK, lw=.8)
        a.grid(axis="y", visible=False)
        a.set_title(f"{title}\nn = {c['n']}", loc="left", fontsize=8)
        a.set_xlabel("Error change (mm)")
    for yy, t in sections:
        ax[0].text(-.03, yy, t, fontsize=7.2, color=MUTED, fontweight="bold", ha="right", transform=ax[0].get_yaxis_transform(), clip_on=False)
    ax[0].set_yticks([r[0] for r in rows], [r[1] for r in rows])
    ax[0].tick_params(axis="y", length=0, labelcolor=INK)
    ax[0].set_ylim(rows[-1][0] - .7, rows[0][0] + 1.4)
    L = lambda **k: Line2D([], [], **k)
    f.legend(handles=[L(color=BLUE, marker="o", lw=2.5, label="better, both CIs exclude 0"), L(color=GRAY, marker="o", lw=2.5, label="not resolved"),
                      L(color=INK, lw=3.4, label="CI, hand and window"), L(color=INK, lw=1, label="CI, time block")],
             loc="outside upper center", ncols=4, fontsize=7, columnspacing=1.1, handlelength=1.6)
    return f


def trajectory(path):
    f, ax = plt.subplots(2, 2, figsize=(7.4, 4.5), layout="constrained", height_ratios=[1.5, 1])
    for j, r in enumerate(json.loads(path.read_text())["rows"]):
        ref, base, full = (np.array(r[k]) * 100 for k in ("reference", "baseline", "full"))
        o, x, (ep, hand, a, b) = ref[30], ax[0, j], r["key"]
        ref, base, full = ref - o, base - o, full - o
        x.plot(*ref[:31, :2].T, color="#bdbdbd", lw=1)
        x.plot(*ref[-31:, :2].T, color="#bdbdbd", lw=1, label="reference, outside gap")
        x.plot(*ref[30:-30, :2].T, color=INK, lw=2.4, label="reference, inside gap")
        x.plot(*base[:, :2].T, color=ORANGE, lw=1.5, ls=(0, (4, 2)), label="baseline")
        x.plot(*full[:, :2].T, color=BLUE, lw=1.5, label="full front end")
        x.plot(*ref[[29, -30], :2].T, "s", color="white", mec=INK, ms=5)
        x.set_aspect("equal", "datalim")
        x.set_xlabel("x (cm)")
        x.set_ylabel("y (cm)")
        x.set_title(("(a) Largest baseline error" if j == 0 else "(b) Median window") + f": {ep}, hand {hand}, [{a}, {b})", loc="left")
        y = ax[1, j]
        for q, c, ls, m in ((base, ORANGE, (0, (4, 2)), r["baseline_mm"]), (full, BLUE, "-", r["full_mm"])):
            y.plot(np.arange(b - a) / 30, 10 * np.linalg.norm(q - ref[30:-30], axis=1), color=c, ls=ls, lw=1.5, label=f"mean {m:.1f} mm")
        y.set_xlabel("Time in gap (s)")
        y.set_ylabel("Error (mm)")
        y.set_ylim(0)
        y.grid(color=GRID, lw=.6)
        y.legend(frameon=False, fontsize=7)
    h, l = ax[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc="outside upper center", ncols=4, frameon=False)
    return f


def weight_feedback(results):
    R = A.feedback_rows(results / "weight_feedback.json")
    n = 12
    x = np.arange(1, n + 1)
    f, ax = plt.subplots(2, 4, figsize=(7.4, 4.1), sharex=True, sharey="row", layout="constrained")
    for j, p in enumerate(DATASETS):
        runs = [r["runs"] for r in R[p]]
        get = lambda m, k: np.array([[np.nan if v is None else v for v in r[m][k]] for r in runs], float)
        for m, label, c, ls in (("exact", "Exact redundancy", BLUE, "-"), ("count", "Count as redundancy (r = n)", ORANGE, "-"), ("count_held", "r = n, weight held after update 1", GREEN, (0, (4, 2)))):
            w = get(m, "w_vce") if m != "count_held" else np.repeat(get("count", "w_vce")[:, :1], n, 1)
            s = get(m, "sse_a")
            for i, v in enumerate((w, s / s[:, :1])):
                q = np.nanpercentile(v, [25, 50, 75], 0)
                ax[i, j].fill_between(x, q[0], q[2], color=c, alpha=.15, lw=0)
                ax[i, j].plot(x, q[1], color=c, ls=ls, lw=1.8, label=label if i == j == 0 else None)
        for a in ax[:, j]:
            a.set_yscale("log")
            a.axvline(3, color="#9c9c9c", lw=.9, ls=":")
            a.set_xticks([1, 3, 6, 9, 12])
        ax[0, j].set_title(f"{DATASETS[p]}{' thinned' if p == 'umi' else ''} (n = {len(runs)})", loc="left")
        ax[1, j].set_xlabel("Weight update k")
    ax[0, 0].set_ylabel("IMU weight for next solve")
    ax[1, 0].set_ylabel("Inertial SSE / SSE at k = 1")
    ax[1, 0].text(5.3, 3e-6, "dotted line: k = 3,\nschedule used", fontsize=7, color=MUTED, va="center")
    f.legend(loc="outside upper center", ncols=3)
    return f


def fault_curves(results):
    V = gate.curves(gate.load(results / "fault_cases_eval.csv"))
    f, ax = plt.subplots(4, 3, figsize=(7.2, 7.2), sharey="row", layout="constrained")
    for i, p in enumerate(DATASETS):
        for j, (k, label) in enumerate((("t", "Translation fault (mm)"), ("R", "Rotation fault (deg)"), ("dt", "Time offset (ms)"))):
            a = ax[i, j]
            for g, c, marker in ((5.0, BLUE, "o"), (2.5, ORANGE, "s")):
                q = sorted((key[3], v) for key, v in V.items() if key[:2] == (p, g) and key[2] in (k, "none"))
                x = np.arange(len(q))
                a.fill_between(x, [v["ci"][0] for _, v in q], [v["ci"][1] for _, v in q], color=c, alpha=.16, lw=0)
                a.plot(x, [v["diff"] for _, v in q], color=c, lw=1.8, marker=marker, ms=4.5, mec="white", mew=.8, label=f"{g:g} s gap" if i == j == 0 else None)
            a.set_xticks(x, [f"{m:g}" for m, _ in q])
            a.axhline(0, color=INK, lw=.8)
            a.grid(axis="x", visible=False)
            if i == 3:
                a.set_xlabel(label)
            if j == 0:
                a.set_ylabel("Added error (mm)")
                a.set_title(f"{DATASETS[p]} ({'gripper-camera' if p == 'umi' else 'IMU-camera'})", loc="left")
    f.legend(loc="outside upper center", ncols=2)
    return f


FIGURES = {"fig1_method": (method, {}), "fig2_component_effects": (component_effects, GRID_STYLE), "fig3_trajectory": (trajectory, {}),
           "fig4_weight_feedback": (weight_feedback, GRID_STYLE), "fig5_fault_curves": (fault_curves, GRID_STYLE)}


def main():
    p = cli.parser(__doc__, out="figures")
    p.add_argument("--results", type=Path, default=paths.RESULTS, help="folder with the per-gap results (default: results/)")
    p.add_argument("--trajectories", type=Path, default=Path("runs/trajectories.json"), help="output of run_trajectories.py, for Fig. 3 (default: %(default)s)")
    p.add_argument("--png", action="store_true", help="also write 150 dpi PNG files")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, (draw, style) in FIGURES.items():
        source = a.trajectories if draw is trajectory else a.results
        if draw is trajectory and not source.is_file():
            print(f"skipped {name}: {source} not found, run scripts/run_trajectories.py --data-root DATA first")
            continue
        with plt.rc_context({**STYLE, **style}):
            f = draw(source)
            f.savefig(a.out / f"{name}.pdf", metadata={"CreationDate": None})
            if a.png:
                f.savefig(a.out / f"{name}.png", dpi=150)
            plt.close(f)
        print(f"wrote {a.out / name}.pdf")


if __name__ == "__main__":
    main()
