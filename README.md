# Competition replays

Two independent attempts at problems from archived competitions, implemented in December 2026. The years below are the competition editions. All results are local experiments.

| Edition | Problem | Approach | Local result |
|---|---|---|---|
| 2024 | [ARC Prize](https://arcprize.org/2024) | Induce short programs from examples and test on unseen grids | 4/400 exact tasks, up from 1/400 for geometric rules |
| 2025 | [Kaggle Santa](https://www.kaggle.com/competitions/santa-2025) | Search periodic packings of a nonconvex polygon | 85.3592 vs. 158.0023 for an upright grid, lower is better |

Use Python 3.12. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
python arc_2024/solve.py
python santa_2025/pack.py
python -m unittest discover -s arc_2024
python -m unittest discover -s santa_2025
```

## 2024 · ARC Prize

Each task gives a handful of input–output grids. The solver tries short transformations in a fixed order and keeps those that fit every demonstration with one shared color map. The baseline uses geometry, tiling and scaling. The extended search can also isolate components, crop around a color, fill holes, and compose object operations with geometry. The same candidate must work on every demonstration before it gets to make a prediction.

The run covers all 400 public [ARC-AGI-1](https://github.com/fchollet/ARC-AGI/tree/aa922be204204ec148a1137fe6ed4d34ddde812b) evaluation tasks at a pinned 2024 revision. A task counts only when every query grid is exactly right. The solver receives each task's demonstrations and query inputs. The scorer sees the query answers after predictions are made. Giving each solver two attempts per grid did not change either score.

Short, whole-grid rules explain only a small fraction of these tasks. The search cannot, for instance, move one object in response to another and then combine their results on a new canvas. [Per-task results](arc_2024/results/tasks.csv) show the selected rules and which tasks they solved. The dataset downloads on first run and its checksum is verified.

## 2025 · Kaggle Santa

Pack up to 200 identical tree-shaped polygons into the smallest enclosing square. The solver places upright and inverted trees in alternating rows, computes safe row spacing from the polygon edges, and sweeps lattice rotations and offsets. For each group size it chooses the best square from the candidates it explored, including an upright rectangular grid.

The score is the sum of squared enclosing side length divided by tree count, over groups of 1 through 200. The search improved all 200 groups against the rectangular grid, reducing the aggregate score by 46.0%. The script writes the Kaggle-format CSV, reads it back, and checks all 20,100 serialized poses for coordinate bounds and polygon overlap. The lattice search restricts the relative positions and orientations; the result is a feasible packing with no optimality certificate.

[Per-group results](santa_2025/results/metrics.csv) · [Layout examples](santa_2025/results/layouts.png)
