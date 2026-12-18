"""Small program search for tasks in the public ARC-AGI-1 evaluation set."""
from argparse import ArgumentParser
import csv
from dataclasses import dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import binary_fill_holes, label

REVISION = "aa922be204204ec148a1137fe6ed4d34ddde812b"
SOURCE = f"https://codeload.github.com/fchollet/ARC-AGI/zip/{REVISION}"
SOURCE_SHA256 = "af5f7e7451bd7654471717123526aff23d3cf042f6083ce2dde7aa4ddd1ea8d9"
Grid = np.ndarray
Transform = Callable[[Grid], Grid | None]


@dataclass(frozen=True)
class Rule:
    name: str
    run: Transform


def identity(a):
    return a


def transform_grid(a, turns, flip):
    a = np.rot90(a, turns)
    return np.fliplr(a) if flip else a


def shrink_blocks(a, y, x):
    ny, nx = a.shape
    if ny % y or nx % x:
        return None
    reduced = a[::y, ::x]
    if np.array_equal(a, scale_grid(reduced, y, x)):
        return reduced
    return None


def scale_grid(a, y, x):
    return np.repeat(np.repeat(a, y, axis=0), x, axis=1)


def mirror(a, axis, reverse_order):
    reflected = np.flip(a, axis=axis)
    pieces = (reflected, a) if reverse_order else (a, reflected)
    return np.concatenate(pieces, axis=axis)


def bbox(a, mask):
    loc = np.nonzero(mask)
    if not len(loc[0]):
        return None
    y, x = loc
    return a[y.min():y.max()+1, x.min():x.max()+1]


def get_background(a, mode):
    if mode == "zero":
        return 0
    return np.bincount(a.ravel(), minlength=10).argmax()


def foreground(a, mode):
    return bbox(a, a != get_background(a, mode))


def select_color(a, color):
    return bbox(a, a == color)


def pick_component(a, mode, largest, crop):
    background = get_background(a, mode)
    components, n = label(a != background)
    if n == 0:
        return None
    sizes = np.bincount(components.ravel())[1:]
    chosen = sizes.argmax() if largest else sizes.argmin()
    mask = components == chosen + 1
    isolated = np.where(mask, a, background)
    return bbox(isolated, mask) if crop else isolated


def holes(a, mode, color):
    mask = a != get_background(a, mode)
    return np.where(binary_fill_holes(mask) & ~mask, color, a)


def compress_adjacent(a):
    rows = np.r_[True, np.any(a[1:] != a[:-1], axis=1)]
    a = a[rows]
    columns = np.r_[True, np.any(a[:, 1:] != a[:, :-1], axis=0)]
    return a[:, columns]


def compose(first, second, a):
    transformed = first(a)
    if transformed is None:
        return None
    return second(transformed)


def geometry():
    rules = [Rule("identity", identity)]
    for turns in range(4):
        for flip in (False, True):
            if turns or flip:
                name = f"rotate{90 * turns}" + ("+flip" if flip else "")
                rules.append(Rule(name, partial(transform_grid, turns=turns, flip=flip)))
    for y, x in ((2, 2), (3, 3), (2, 1), (1, 2), (3, 1), (1, 3), (2, 3), (3, 2)):
        rules.append(Rule(f"scale_{y}x{x}", partial(scale_grid, y=y, x=x)))
        rules.append(Rule(f"shrink_{y}x{x}", partial(shrink_blocks, y=y, x=x)))
        rules.append(Rule(f"tile_{y}x{x}", partial(np.tile, reps=(y, x))))
    for axis in (0, 1):
        for reverse in (False, True):
            rules.append(Rule(f"mirror_{axis}_{int(reverse)}",
                              partial(mirror, axis=axis, reverse_order=reverse)))
    return rules


def rules_for(demos):
    simple = geometry()
    objects = [Rule("compress_adjacent", compress_adjacent)]
    input_colors = sorted(set(int(c) for x, _ in demos for c in np.unique(x)))
    output_colors = sorted(set(int(c) for _, y in demos for c in np.unique(y)))
    for mode in ("zero", "mode"):
        objects.append(Rule(f"crop_foreground_{mode}", partial(foreground, mode=mode)))
        for largest in (True, False):
            size = "largest" if largest else "smallest"
            for crop in (False, True):
                pick = partial(pick_component, mode=mode, largest=largest, crop=crop)
                objects.append(Rule(f"component_{size}_{mode}_{'crop' if crop else 'mask'}", pick))
        for c in output_colors:
            objects.append(Rule(f"fill_holes_{mode}_{c}", partial(holes, mode=mode, color=c)))
    for c in input_colors:
        objects.append(Rule(f"crop_color_{c}", partial(select_color, color=c)))
    composites = [Rule(f"{first.name}>{second.name}", partial(compose, first.run, second.run))
                  for first in objects if not first.name.startswith("fill_holes")
                  for second in simple[1:]]
    return simple, objects + composites


def infer_palette(rule, demos):
    """Fit one consistent lookup table across all support grids."""
    joint = np.zeros(100, dtype=bool)
    for source, target in demos:
        transformed = rule.run(source)
        if transformed is None or transformed.shape != target.shape:
            return None
        joint[np.unique(10 * transformed.ravel() + target.ravel())] = True
        if (joint.reshape((10, 10)).sum(axis=1) > 1).any():
            return None
    mapping = np.arange(10, dtype=np.uint8)
    source, target = np.where(joint.reshape((10, 10)))
    mapping[source] = target
    return mapping


def solve(demos, queries, rules, n_attempts=2):
    predictions = []
    for rule in rules:
        palette = infer_palette(rule, demos)
        if palette is None:
            continue
        proposed = [rule.run(q) for q in queries]
        if any(grid is None or max(grid.shape) > 30 for grid in proposed):
            continue
        outputs = [palette[grid] for grid in proposed]
        if any(all(np.array_equal(a, b) for a, b in zip(outputs, previous))
               for _, previous in predictions):
            continue
        predictions.append((rule.name, outputs))
        if len(predictions) == n_attempts:
            break
    if not predictions:
        return [("fallback_identity", queries)]
    return predictions


def is_correct(predictions, expected, attempts):
    return all(any(np.array_equal(output[i], grid) for _, output in predictions[:attempts])
               for i, grid in enumerate(expected))


def dataset(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
            temporary = Path(pending.name)
        try:
            urlretrieve(SOURCE, temporary)
            if hashlib.sha256(temporary.read_bytes()).hexdigest() != SOURCE_SHA256:
                raise ValueError("Unexpected ARC archive checksum")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected ARC archive checksum")
    prefix = f"ARC-AGI-{REVISION}/data/evaluation/"
    with ZipFile(path) as archive:
        files = sorted(n for n in archive.namelist() if n.startswith(prefix) and n.endswith(".json"))
        if len(files) != 400:
            raise ValueError("Expected 400 public evaluation tasks")
        for filename in files:
            yield Path(filename).stem, json.loads(archive.read(filename))


def grid(rows):
    a = np.asarray(rows)
    if (a.ndim != 2 or not a.size or max(a.shape) > 30
            or a.dtype.kind not in "iu" or a.min() < 0 or a.max() > 9):
        raise ValueError("Invalid ARC grid")
    return a.astype(np.uint8)


def evaluate(archive):
    result = []
    for task_id, task in dataset(archive):
        demos = [(grid(d["input"]), grid(d["output"])) for d in task["train"]]
        queries = [grid(q["input"]) for q in task["test"]]
        simple, extended = rules_for(demos)
        # Outputs are revealed only to the scorer, after both searches.
        basic = solve(demos, queries, simple)
        composed = solve(demos, queries, simple + extended)
        actual = [grid(q["output"]) for q in task["test"]]
        row = {"task": task_id, "test_grids": len(actual)}
        for name, guesses in (("geometry", basic), ("extended", composed)):
            row[f"{name}_top1"] = is_correct(guesses, actual, 1)
            row[f"{name}_top2"] = is_correct(guesses, actual, 2)
            row[f"{name}_programs"] = " | ".join(p for p, _ in guesses)
        result.append(row)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/arc-agi-1.zip"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    rows = evaluate(args.data)
    totals = {key: sum(row[key] for row in rows) for key in
              ("geometry_top1", "geometry_top2", "extended_top1", "extended_top2")}
    totals.update(evaluated_tasks=len(rows), source_revision=REVISION, source_sha256=SOURCE_SHA256)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "tasks.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
