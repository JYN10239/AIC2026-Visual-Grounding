"""CPU utilities shared by the two standalone releases."""
from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            files = [n for n in archive.namelist() if not n.endswith("/")]
            if len(files) != 1 or not files[0].lower().endswith(".json"):
                raise ValueError("Prediction ZIP must contain exactly one JSON file")
            raw = archive.read(files[0]).decode("utf-8-sig")
    else:
        raw = path.read_text(encoding="utf-8-sig")
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=reject_constant)


def read_records(path, unlabelled=False):
    data = read_json(path)
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty ID -> record JSON object")
    for key, record in data.items():
        if not isinstance(record, dict):
            raise ValueError(f"{key}: record must be an object")
        if not all(isinstance(record.get(f), str) and record[f].strip() for f in ("visible", "query")):
            raise ValueError(f"{key}: visible/query must be nonempty strings")
        if unlabelled and ("bbox" in record or "bbox_2d" in record):
            raise ValueError(f"{key}: use the original unlabelled queries JSON")
    return data


def valid_box(box):
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and 0 <= x <= 1 for x in box)
            and box[0] < box[2] and box[1] < box[3])


def metadata(record):
    return {k: v for k, v in record.items() if k != "bbox"}


def validate_predictions(records, predictions, complete=True):
    if not isinstance(predictions, dict):
        raise ValueError("Predictions must be an object")
    if set(predictions) - set(records) or (complete and set(records) != set(predictions)):
        raise ValueError("Prediction IDs do not match input IDs")
    for key, record in predictions.items():
        if not isinstance(record, dict) or not valid_box(record.get("bbox")):
            raise ValueError(f"{key}: invalid normalized bbox")
        if metadata(record) != metadata(records[key]):
            raise ValueError(f"{key}: non-bbox fields differ from input")


def write_submission(records, predictions, output_dir):
    validate_predictions(records, predictions, complete=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "submission.json"
    zip_path = output_dir / "submission.zip"
    atomic_json(json_path, {k: {**metadata(records[k]), "bbox": list(predictions[k]["bbox"])} for k in records})
    temp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(json_path, "submission.json")
    temp.replace(zip_path)
    return {"json": str(json_path), "zip": str(zip_path), "sha256": sha256_file(zip_path)}


def resolve_image(visible, input_path, data_root):
    visible = Path(visible)
    candidates = [visible] if visible.is_absolute() else [Path(root) / visible for root in
                  (data_root, Path(input_path).parent, Path(input_path).parent.parent)]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(str(visible))


def inspect_images(records, input_path, data_root):
    from PIL import Image
    result = {}
    for visible in sorted({r["visible"] for r in records.values()}):
        path = resolve_image(visible, input_path, data_root)
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        stat = path.stat()
        result[visible] = {"path": str(path), "width": width, "height": height,
                           "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                           "sha256": sha256_file(path)}
    return result


def model_identity(model, adapter):
    result = {}
    for kind, root in (("model", model), ("adapter", adapter)):
        if root is None:
            result[kind] = None
            continue
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(str(root))
        files = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file() or any(p in {"checkpoints", ".cache", "__pycache__"} for p in path.relative_to(root).parts):
                continue
            if path.suffix.lower() not in {".json", ".jinja", ".txt", ".model", ".safetensors", ".bin"}:
                continue
            st = path.stat()
            row = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
            # The adapter is content-hashed. Large base shards use file metadata;
            # all model config/tokenizer/template files are content-hashed.
            if kind == "adapter" or path.suffix.lower() not in {".safetensors", ".bin"}:
                row["sha256"] = sha256_file(path)
            files[path.relative_to(root).as_posix()] = row
        if not files:
            raise ValueError(f"No model metadata/weights in {root}")
        if kind == "adapter" and "adapter_config.json" not in files:
            raise ValueError(f"Missing adapter_config.json: {root}")
        result[kind] = {"path": str(root), "files": files}
    return result


def code_identity(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha256_file(p)
            for p in sorted(directory.rglob("*.py"))
            if not any(x in {"tests", "__pycache__"} for x in p.relative_to(directory).parts)}


class RunLock:
    """Kernel-backed lock; no stale lock after a crash or hard timeout."""
    def __init__(self, directory):
        self.path = Path(directory) / ".run.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0)
        self.stream.write(b"0")
        self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError(f"Another process is using {self.path.parent}") from exc
        return self

    def __exit__(self, *_):
        if self.stream:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
