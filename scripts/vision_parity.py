"""Compare the C++ vision pipeline with the Python reference on LFW; write docs/parity.md.

Run through ``uv run tasks.py parity`` after ``uv run tasks.py build-vision``. Both
pipelines run the modern profile (config/pipeline.yaml) over every image of the LFW
View 2 pairs: the Python one in this process, the C++ one through
``vaultgate-vision-embed``. The report compares, image by image, the face count, the
subject each picks and its box, and the cosine between the two embeddings; then
pair by pair, the verification scores and the decisions at each calibrated
operating point. Nothing here is a pass/fail gate: the numbers are measured and
published, and the tolerance is decided from them.
"""

import argparse
import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import vaultgate
from vaultgate.evaluation.datasets import Pair, load_datasets, prepare_lfw
from vaultgate.evaluation.metrics import equal_error_rate, kfold_accuracy
from vaultgate.log import configure_logging
from vaultgate.model_store import ModelStore, load_manifest
from vaultgate.pipeline.acquisition import decode_image_file, new_frame
from vaultgate.pipeline.classification import Metric
from vaultgate.pipeline.config import load_pipeline_config
from vaultgate.pipeline.factory import build_pipeline
from vaultgate.pipeline.thresholds import load_thresholds

ROOT = Path(__file__).resolve().parent.parent
PROGRESS_EVERY = 1000


@dataclass(frozen=True)
class Observation:
    """What one implementation found in one image."""

    faces: int
    box: tuple[float, float, float, float] | None
    embedding: npt.NDArray[np.float64] | None


def _default_embed_binary() -> Path:
    name = "vaultgate-vision-embed.exe" if os.name == "nt" else "vaultgate-vision-embed"
    if os.name == "nt":
        return ROOT / "vision" / "build" / "windows-msvc" / "Release" / name
    return ROOT / "vision" / "build" / "linux" / name


def _revision() -> str:
    found = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return found.stdout.strip() or "unknown"


def observe_python(config: Path, models: ModelStore, paths: Sequence[Path]) -> list[Observation]:
    pipeline = build_pipeline(load_pipeline_config(config), models)
    found = []
    for n, path in enumerate(paths, start=1):
        image = decode_image_file(path)
        faces = pipeline.analyze(new_frame(image, f"file:{path.name}")).face_count
        subject = pipeline.embed_subject(image)
        if subject is None:
            found.append(Observation(faces, None, None))
        else:
            embedding, face = subject
            box = (face.box.x, face.box.y, face.box.width, face.box.height)
            found.append(Observation(faces, box, embedding.astype(np.float64)))
        if n % PROGRESS_EVERY == 0:
            print(f"python: {n} of {len(paths)} images", file=sys.stderr, flush=True)
    return found


def observe_cpp(binary: Path, config: Path, paths: Sequence[Path]) -> list[Observation]:
    command = [str(binary), "--config", str(config)]
    listing = "".join(f"{path}\n" for path in paths)
    print(f"c++: {len(paths)} images through {binary.name}", file=sys.stderr, flush=True)
    result = subprocess.run(
        command, input=listing.encode(), capture_output=True, cwd=ROOT, check=False
    )
    if result.returncode != 0:
        sys.exit(f"{binary.name} failed: {result.stderr.decode(errors='replace')}")
    lines = [json.loads(line) for line in result.stdout.decode().splitlines()]
    if len(lines) != len(paths):
        sys.exit(f"{binary.name} answered {len(lines)} of {len(paths)} images")
    found = []
    for line, path in zip(lines, paths, strict=True):
        if Path(line["image"]) != path or "error" in line:
            sys.exit(f"{binary.name} could not process {path}: {line.get('error')}")
        embedding = line["embedding"]
        box = line["box"]
        found.append(
            Observation(
                int(line["faces"]),
                None if box is None else (box[0], box[1], box[2], box[3]),
                None if embedding is None else np.asarray(embedding, dtype=np.float64),
            )
        )
    return found


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    w = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    h = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    union = aw * ah + bw * bh - w * h
    return w * h / union if union > 0 else 0.0


def cosine(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def quantiles(values: Sequence[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    return {
        "min": float(data.min()),
        "p0.1": float(np.quantile(data, 0.001)),
        "p1": float(np.quantile(data, 0.01)),
        "median": float(np.median(data)),
        "p99": float(np.quantile(data, 0.99)),
        "p99.9": float(np.quantile(data, 0.999)),
        "max": float(data.max()),
    }


def compare(
    images: Sequence[str],
    python: Sequence[Observation],
    cpp: Sequence[Observation],
    pairs: Sequence[Pair],
    thresholds: Mapping[str, float],
) -> dict[str, Any]:
    index = {image: n for n, image in enumerate(images)}
    count_mismatches = [
        im for im, p, c in zip(images, python, cpp, strict=True) if p.faces != c.faces
    ]
    subject_mismatches = [
        im
        for im, p, c in zip(images, python, cpp, strict=True)
        if (p.box is None) != (c.box is None)
    ]
    both = [(p, c) for p, c in zip(python, cpp, strict=True) if p.box and c.box]
    ious = [iou(p.box, c.box) for p, c in both if p.box and c.box]
    cosines = [
        cosine(p.embedding, c.embedding)
        for p, c in both
        if p.embedding is not None and c.embedding is not None
    ]

    def pair_scores(found: Sequence[Observation]) -> tuple[list[float], list[bool], list[int]]:
        scores, labels, folds = [], [], []
        for pair in pairs:
            left, right = found[index[pair.left]].embedding, found[index[pair.right]].embedding
            if left is None or right is None:
                scores.append(math.nan)
            else:
                scores.append(cosine(left, right))
            labels.append(pair.genuine)
            folds.append(pair.fold)
        return scores, labels, folds

    report: dict[str, Any] = {
        "images": len(images),
        "pairs": len(pairs),
        "face_count_mismatches": count_mismatches,
        "subject_mismatches": subject_mismatches,
        "box_iou": quantiles(ious) if ious else None,
        "embedding_cosine": quantiles(cosines) if cosines else None,
        "techniques": {},
    }
    py_scores, labels, folds = pair_scores(python)
    cpp_scores, _, _ = pair_scores(cpp)
    usable = [
        n for n in range(len(pairs)) if math.isfinite(py_scores[n]) and math.isfinite(cpp_scores[n])
    ]
    deltas = [abs(py_scores[n] - cpp_scores[n]) for n in usable]
    report["pair_score_delta"] = quantiles(deltas) if deltas else None
    report["pairs_scored_by_both"] = len(usable)
    for name, scores in (("python", py_scores), ("cpp", cpp_scores)):
        kept = [n for n in range(len(pairs)) if math.isfinite(scores[n])]
        genuine = [scores[n] for n in kept if labels[n]]
        impostor = [scores[n] for n in kept if not labels[n]]
        eer, _ = equal_error_rate(genuine, impostor, Metric.COSINE_SIMILARITY)
        mean, std = kfold_accuracy(
            [scores[n] for n in kept],
            [labels[n] for n in kept],
            [folds[n] for n in kept],
            Metric.COSINE_SIMILARITY,
        )
        report["techniques"][name] = {
            "pairs_scored": len(kept),
            "eer": eer,
            "accuracy": mean,
            "accuracy_std": std,
        }
    flips: dict[str, dict[str, int]] = {}
    for point, threshold in thresholds.items():
        tally = {"genuine": 0, "impostor": 0}
        for n in usable:
            if (py_scores[n] >= threshold) != (cpp_scores[n] >= threshold):
                tally["genuine" if labels[n] else "impostor"] += 1
        flips[point] = {"threshold": threshold, **tally}  # type: ignore[dict-item]
    report["decision_flips"] = flips
    return report


def render(report: Mapping[str, Any], meta: Mapping[str, str]) -> str:
    def q(
        stats: Mapping[str, float] | None,
        fmt: str,
        keys: Sequence[str] = ("min", "p0.1", "p1", "median"),
    ) -> str:
        if stats is None:
            return "n/a"
        return " / ".join(f"{stats[k]:{fmt}}" for k in keys)

    py, cpp = report["techniques"]["python"], report["techniques"]["cpp"]
    lines = [
        "# Vision parity: C++ and Python pipelines",
        "",
        "Generated by `uv run tasks.py parity`; do not edit by hand.",
        "",
        f"- **Generated**: {meta['date']}, vaultgate {meta['version']}, "
        f"revision `{meta['revision']}`",
        f"- **Platform**: {meta['platform']}",
        "- **Profile**: `config/pipeline.yaml` (YuNet 2023mar, SFace 2021dec), "
        "Python through `opencv-python-headless`, C++ through the vcpkg OpenCV build",
        f"- **Images**: {report['images']} (every image of the LFW View 2 pairs)",
        "",
        "## Per image",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| Face count differs | {len(report['face_count_mismatches'])} of {report['images']} |",
        f"| Subject found by one only "
        f"| {len(report['subject_mismatches'])} of {report['images']} |",
        f"| Subject box IoU (min / p0.1 / p1 / median) | {q(report['box_iou'], '.4f')} |",
        f"| Embedding cosine, C++ vs Python (min / p0.1 / p1 / median) "
        f"| {q(report['embedding_cosine'], '.6f')} |",
        "",
        "## Per pair",
        "",
        f"Pairs scored by both: {report['pairs_scored_by_both']} of {report['pairs']}.",
        "Absolute score difference (median / p99 / p99.9 / max): "
        f"{q(report['pair_score_delta'], '.2e', ('median', 'p99', 'p99.9', 'max'))}."
        if report["pair_score_delta"]
        else "No pair was scored by both.",
        "",
        "| Implementation | Pairs scored | EER | 10-fold accuracy |",
        "| --- | --- | --- | --- |",
        f"| Python | {py['pairs_scored']} | {py['eer']:.2%} "
        f"| {py['accuracy']:.2%} ± {py['accuracy_std']:.2%} |",
        f"| C++ | {cpp['pairs_scored']} | {cpp['eer']:.2%} "
        f"| {cpp['accuracy']:.2%} ± {cpp['accuracy_std']:.2%} |",
        "",
        "Decisions that differ between the implementations at the calibrated operating points "
        "(`config/thresholds.yaml`):",
        "",
        "| Operating point | Threshold | Genuine pairs flipped | Impostor pairs flipped |",
        "| --- | --- | --- | --- |",
    ]
    for point, flip in report["decision_flips"].items():
        lines.append(
            f"| `{point}` | {flip['threshold']:.4f} | {flip['genuine']} | {flip['impostor']} |"
        )
    for title, key in (
        ("Images whose face count differs", "face_count_mismatches"),
        ("Images where only one implementation found a subject", "subject_mismatches"),
    ):
        if report[key]:
            lines += ["", f"### {title}", ""]
            lines += [f"- `{image}`" for image in report[key][:50]]
            if len(report[key]) > 50:  # noqa: PLR2004
                lines.append(f"- … and {len(report[key]) - 50} more")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed-binary", type=Path, default=_default_embed_binary())
    parser.add_argument("--pipeline", type=Path, default=ROOT / "config" / "pipeline.yaml")
    parser.add_argument("--datasets", type=Path, default=ROOT / "config" / "datasets.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "datasets" / "lfw")
    parser.add_argument("--models", type=Path, default=ROOT / "config" / "models.yaml")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "data" / "models")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "config" / "thresholds.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "parity.md")
    parser.add_argument("--json", type=Path, default=ROOT / "data" / "cache" / "parity.json")
    args = parser.parse_args(argv)
    configure_logging("WARNING", "text")

    if not args.embed_binary.is_file():
        sys.exit(f"no {args.embed_binary}; run `uv run tasks.py build-vision`")
    root, pairs = prepare_lfw(load_datasets(args.datasets), args.data_dir)
    images = sorted({image for pair in pairs for image in (pair.left, pair.right)})
    paths = [root / image for image in images]
    models = ModelStore(load_manifest(args.models), args.models_dir)
    python = observe_python(args.pipeline, models, paths)
    cpp = observe_cpp(args.embed_binary, args.pipeline, paths)

    technique = load_thresholds(args.thresholds).technique("sface_2021dec", "yunet_2023mar")
    thresholds = {
        name: technique.threshold(name).value for name in sorted(technique.operating_points)
    }
    report = compare(images, python, cpp, pairs, thresholds)
    meta = {
        "date": datetime.now(UTC).date().isoformat(),
        "version": vaultgate.__version__,
        "revision": _revision(),
        "platform": f"{sys.platform}, Python {sys.version.split()[0]}",
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({"meta": meta, **report}, indent=1), encoding="utf-8")
    args.output.write_text(render(report, meta), encoding="utf-8", newline="\n")
    print(f"wrote {args.output.relative_to(ROOT)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
