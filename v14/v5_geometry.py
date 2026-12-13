"""V5 adaptive local refinement geometry, copied as a new implementation."""

from __future__ import annotations

import random
from typing import Sequence

from PIL import Image


def box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = box_area(first) + box_area(second) - intersection
    return intersection / union if union else 0.0


def clamp_box(box: Sequence[float]) -> list[float]:
    values = [max(0.0, min(1.0, float(value))) for value in box]
    if values[2] <= values[0]:
        values[2] = min(1.0, values[0] + 1e-4)
    if values[3] <= values[1]:
        values[3] = min(1.0, values[1] + 1e-4)
    return values


def expanded_crop(box: Sequence[float], scale: float, min_side: float, max_side: float) -> tuple[float, float, float, float]:
    width, height = max(1e-4, box[2] - box[0]), max(1e-4, box[3] - box[1])
    side = min(max_side, max(min_side, scale * max(width, height)))
    side = min(1.0, max(side, max(width, height)))
    center_x, center_y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    left = max(0.0, min(1.0 - side, center_x - side / 2))
    top = max(0.0, min(1.0 - side, center_y - side / 2))
    return left, top, left + side, top + side


def crop_image(source: Image.Image, crop: Sequence[float]) -> Image.Image:
    left, top, right, bottom = crop
    width, height = source.size
    pixels = (max(0, round(left * width)), max(0, round(top * height)), min(width, max(1, round(right * width))), min(height, max(1, round(bottom * height))))
    if pixels[2] <= pixels[0]:
        pixels = (pixels[0], pixels[1], min(width, pixels[0] + 1), pixels[3])
    if pixels[3] <= pixels[1]:
        pixels = (pixels[0], pixels[1], pixels[2], min(height, pixels[1] + 1))
    return source.crop(pixels).convert("RGB")


def map_box_from_crop(local_box: Sequence[float], crop: Sequence[float]) -> list[float]:
    left, top, right, bottom = crop
    return clamp_box([left + local_box[0] * (right - left), top + local_box[1] * (bottom - top), left + local_box[2] * (right - left), top + local_box[3] * (bottom - top)])


def blend_boxes(full_box: Sequence[float], local_box: Sequence[float], weight: float) -> list[float]:
    return clamp_box([(1 - weight) * full_box[i] + weight * local_box[i] for i in range(4)])


def crop_box_for_target(target: Sequence[float], rng: random.Random, scale_min: float, scale_max: float, min_side: float, max_side: float) -> tuple[tuple[float, float, float, float], list[float]]:
    target_width, target_height = max(1e-4, target[2] - target[0]), max(1e-4, target[3] - target[1])
    target_side = max(target_width, target_height)
    side = min(max_side, max(min_side, target_side * rng.uniform(scale_min, scale_max)))
    side = min(1.0, max(side, target_side))

    def sample_start(low: float, high: float) -> float:
        low, high = max(0.0, low), min(1.0 - side, high)
        return low if high <= low else rng.uniform(low, high)

    left, top = sample_start(target[2] - side, target[0]), sample_start(target[3] - side, target[1])
    crop = (left, top, left + side, top + side)
    remapped = [(target[0] - left) / side, (target[1] - top) / side, (target[2] - left) / side, (target[3] - top) / side]
    return crop, remapped
