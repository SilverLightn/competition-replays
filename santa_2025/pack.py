"""Reproduce the Santa 2025 packing metric with deterministic lattice search."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from shapely import STRtree
from shapely.geometry import Polygon

GAP = 0.00005
TRUNK, BASE, MIDDLE, TOP = 0.15, 0.70, 0.40, 0.25
TREE = np.array([
    (0, .8), (TOP / 2, .5), (TOP / 4, .5), (MIDDLE / 2, .25),
    (MIDDLE / 4, .25), (BASE / 2, 0), (TRUNK / 2, 0), (TRUNK / 2, -.2),
    (-TRUNK / 2, -.2), (-TRUNK / 2, 0), (-BASE / 2, 0), (-MIDDLE / 4, .25),
    (-MIDDLE / 2, .25), (-TOP / 4, .5), (-TOP / 2, .5),
])
MAX_TREES = 200
COLUMNS = ("id", "x", "y", "deg")


@dataclass(frozen=True)
class Cell:
    pitch: float
    period: float
    x_offset: float
    rise: float

    @property
    def area_per_tree(self):
        return self.pitch * self.period / 2


def rotation(degrees):
    rad = np.deg2rad(degrees)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s], [s, c]])


def nonvertical_edges(vertices):
    start = vertices
    end = np.roll(vertices, -1, axis=0)
    mask = np.abs(end[:, 0] - start[:, 0]) > 1e-12
    start, end = start[mask], end[mask]
    slope = (end[:, 1] - start[:, 1]) / (end[:, 0] - start[:, 0])
    intercept = start[:, 1] - slope * start[:, 0]
    return np.column_stack((np.minimum(start[:, 0], end[:, 0]),
                            np.maximum(start[:, 0], end[:, 0]), slope, intercept))


UP_EDGES, DOWN_EDGES = nonvertical_edges(TREE), nonvertical_edges(-TREE)


def minimum_rise(lower, upper, offset):
    """Shift the upper tree above the other at every shared x-coordinate."""
    lo = np.maximum(lower[:, None, 0], upper[None, :, 0] + offset)
    hi = np.minimum(lower[:, None, 1], upper[None, :, 1] + offset)
    slope = lower[:, None, 2] - upper[None, :, 2]
    intercept = lower[:, None, 3] - upper[None, :, 3] + offset * upper[None, :, 2]
    # At common x, the gap between each pair of edges is linear.
    gap = np.maximum(slope * lo + intercept, slope * hi + intercept)
    return max(0.0, np.where(lo <= hi + 1e-12, gap, -np.inf).max())


def candidate_cells():
    by_pitch = []
    for pitch in np.linspace(BASE + GAP, 0.92, 12):
        options = []
        for offset in np.linspace(0.0, pitch / 2, 21):
            rise = max(minimum_rise(UP_EDGES, DOWN_EDGES, offset + k*pitch)
                       for k in (-1, 0, 1)) + GAP
            next_rise = max(minimum_rise(DOWN_EDGES, UP_EDGES, -offset + k*pitch)
                            for k in (-1, 0, 1)) + GAP
            period = max(1.0 + GAP, rise + next_rise)
            options.append(Cell(pitch, period, offset, rise))
        by_pitch.append(min(options, key=lambda cell: cell.area_per_tree))
    return sorted(by_pitch, key=lambda cell: cell.area_per_tree)[:6]


def baseline(n):
    def score(columns):
        rows = (n + columns - 1) // columns
        return max(BASE + (columns - 1) * (BASE + GAP), 1.0 + (rows - 1) * (1.0 + GAP))

    columns = min(range(1, n + 1), key=score)
    i = np.arange(n)
    return np.column_stack((i % columns * (BASE + GAP), i // columns * (1.0 + GAP), np.zeros(n)))


def polygons_for(layout):
    return [Polygon(TREE @ rotation(deg).T + (x, y)) for x, y, deg in layout]


def enclosing_side(polygons):
    bounds = np.array([p.bounds for p in polygons])
    return max(bounds[:, 2].max() - bounds[:, 0].min(), bounds[:, 3].max() - bounds[:, 1].min())


def verify_layout(layout):
    if (layout.ndim != 2 or layout.shape[1] != 3 or not len(layout)
            or not np.isfinite(layout).all() or np.abs(layout[:, :2]).max() > 100):
        raise ValueError("Invalid tree parameters")
    polygons = polygons_for(layout)
    left, right = STRtree(polygons).query(polygons, predicate="intersects")
    for i, j in zip(left, right):
        if i < j and not polygons[i].touches(polygons[j]):
            raise ValueError(f"Overlap between trees {i} and {j}")
    return enclosing_side(polygons)


def lattice(cell, upright, extent):
    u, v = np.meshgrid(np.arange(-extent, extent + 1), np.arange(-extent, extent + 1))
    first = np.column_stack((u.ravel() * cell.pitch, v.ravel() * cell.period))
    if upright:
        return first, np.zeros(len(first), dtype=int)
    second = first + np.array([cell.x_offset, cell.rise])
    return np.vstack((first, second)), np.repeat([0, 1], len(first))


def best_layouts(count):
    layouts = [baseline(n) for n in range(1, count + 1)]
    baseline_sides = np.array([enclosing_side(polygons_for(p)) for p in layouts])
    best_sides = baseline_sides.copy()
    upright = Cell(BASE + GAP, 1.0 + GAP, 0.0, 0.0)
    extent = int(np.ceil(np.sqrt(count))) + 2
    for cell in [upright, *candidate_cells()]:
        points, orientation = lattice(cell, cell is upright, extent)
        for degrees in range(-45, 46, 3):
            matrix = rotation(degrees)
            rotated = points @ matrix.T
            a = TREE @ matrix.T
            vertices = np.stack((a, -a))[orientation]
            lower = rotated + vertices.min(axis=1)
            upper = rotated + vertices.max(axis=1)
            for xfrac in (0.0, .25, .5, .75):
                for yfrac in (0.0, .25, .5, .75):
                    center = np.array([xfrac * cell.pitch, yfrac * cell.period]) @ matrix.T
                    radius = np.maximum(center - lower, upper - center).max(axis=1)
                    order = np.argsort(radius, kind="stable")[:count]
                    starts = np.minimum.accumulate(lower[order], axis=0)
                    stops = np.maximum.accumulate(upper[order], axis=0)
                    side = (stops - starts).max(axis=1)
                    for i in np.flatnonzero(side + 1e-10 < best_sides):
                        chosen = order[:i + 1]
                        # Center each selected parcel and keep the serialized geometry.
                        offsets = rotated[chosen] - (starts[i] + stops[i]) / 2
                        layout = np.column_stack((offsets, (degrees + orientation[chosen] * 180) % 360))
                        layouts[i] = np.round(layout, decimals=10)
                        best_sides[i] = side[i]
    return layouts, baseline_sides


def write_layouts(path, layouts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for n, layout in enumerate(layouts, 1):
            for i, row in enumerate(layout):
                writer.writerow([f"{n:03d}_{i}", *(f"s{v:.10f}" for v in row)])


def read_layouts(path, count):
    layouts = [[] for _ in range(count)]
    with path.open(newline="") as file:
        reader = csv.reader(file)
        if next(reader, []) != list(COLUMNS):
            raise ValueError("Expected id, x, y, deg columns")
        for index, row in enumerate(reader, 2):
            if len(row) != 4:
                raise ValueError(f"Expected four fields at row {index}")
            tree_id, *values = row
            group, _, _ = tree_id.partition("_")
            n = int(group) if group.isdecimal() else 0
            if not 1 <= n <= count or tree_id != f"{n:03d}_{len(layouts[n-1])}":
                raise ValueError(f"Unexpected tree ID at row {index}")
            if not all(v.startswith("s") for v in values):
                raise ValueError(f"Expected s-prefixed values for {tree_id}")
            layouts[n-1].append([float(v[1:]) for v in values])
    if any(len(group) != n for n, group in enumerate(layouts, 1)):
        raise ValueError("Submission groups must have their required counts")
    return [np.asarray(group) for group in layouts]


def write_results(out, layouts, baseline_sides):
    sides = np.array([verify_layout(layout) for layout in layouts])
    n = np.arange(1, len(layouts) + 1)
    target = sides**2 / n
    baseline_scores = baseline_sides**2 / n
    totals = {
        "validated_groups": len(n), "validated_trees": int(n.sum()),
        "grid_total": round(float(baseline_scores.sum()), 8),
        "lattice_total": round(float(target.sum()), 8),
        "improved_groups": int((sides + 1e-8 < baseline_sides).sum()),
        "improvement_pct": round(float(100*(1-target.sum()/baseline_scores.sum())), 4),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    with (out / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["n", "grid_side", "lattice_side", "grid_score", "lattice_score"])
        for group, base, side, bs, es in zip(n, baseline_sides, sides, baseline_scores, target):
            writer.writerow([group, f"{base:.10f}", f"{side:.10f}", f"{bs:.10f}", f"{es:.10f}"])
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.25), layout="constrained")
    for ax, group in zip(axes, (12, 48, 200)):
        if group > len(layouts):
            ax.set_visible(False)
            continue
        boxes = polygons_for(layouts[group - 1])
        faces = [list(p.exterior.coords) for p in boxes]
        ax.add_collection(PolyCollection(faces, facecolors="#b5dab2",
                                          edgecolors="#245a43", linewidths=.45))
        ax.autoscale_view()
        ax.set(aspect="equal", title=f"{group} trees  ·  side {sides[group-1]:.3f}")
        ax.axis("off")
    fig.savefig(out / "layouts.png", dpi=150)
    plt.close(fig)
    print(json.dumps(totals, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=MAX_TREES)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--submission", type=Path, default=Path("data/santa-2025.csv"))
    args = parser.parse_args()
    if not 1 <= args.count <= MAX_TREES:
        parser.error("--count must be between 1 and 200")
    layouts, baseline_sides = best_layouts(args.count)
    write_layouts(args.submission, layouts)
    # Validate exactly the coordinates written to the submission CSV.
    write_results(args.output, read_layouts(args.submission, args.count), baseline_sides)


if __name__ == "__main__":
    main()
