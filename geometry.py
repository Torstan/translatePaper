"""Rectangle operations independent of content type and rendering policy."""

import math
from collections.abc import Sequence


def block_bbox(block) -> tuple[float, float, float, float]:
    return block["xMin"], block["yMin"], block["xMax"], block["yMax"]


def bbox_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_union(boxes) -> tuple[float, float, float, float]:
    """Enclose a nonempty iterable of boxes."""
    boxes = list(boxes)
    return (
        min(box[0] for box in boxes), min(box[1] for box in boxes),
        max(box[2] for box in boxes), max(box[3] for box in boxes),
    )


def bbox_center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def bbox_contains_point(box, point) -> bool:
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def bbox_contains(inner, outer, *, tolerance: float) -> bool:
    return (
        inner[0] >= outer[0] - tolerance and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance and inner[3] <= outer[3] + tolerance
    )


def bbox_overlap_width(left, right) -> float:
    return max(0.0, min(left[2], right[2]) - max(left[0], right[0]))


def bbox_overlap_height(left, right) -> float:
    return max(0.0, min(left[3], right[3]) - max(left[1], right[1]))


def expanded_bbox(box, pad_x: float = 0.0, pad_y: float = 0.0):
    return box[0] - pad_x, box[1] - pad_y, box[2] + pad_x, box[3] + pad_y


def clamp_bbox(box, page_size):
    width, height = page_size
    return max(0.0, box[0]), max(0.0, box[1]), min(width, box[2]), min(height, box[3])


def clamped_expanded_bbox(box, page_size, pad_x: float = 0.0, pad_y: float = 0.0):
    return clamp_bbox(expanded_bbox(box, pad_x, pad_y), page_size)


def page_to_pixel_crop_box(image_size, bbox, page_size) -> tuple[int, int, int, int]:
    """Round outwards to include every source pixel touched by a page rectangle."""
    width, height = image_size
    page_width, page_height = page_size
    if page_width <= 0 or page_height <= 0:
        return 0, 0, 0, 0
    scale_x, scale_y = width / page_width, height / page_height
    return (
        max(0, math.floor(bbox[0] * scale_x)),
        max(0, math.floor(bbox[1] * scale_y)),
        min(width, math.ceil(bbox[2] * scale_x)),
        min(height, math.ceil(bbox[3] * scale_y)),
    )


def bbox_intersection(
    left: Sequence[float], right: Sequence[float],
) -> tuple[float, float, float, float] | None:
    """Return the positive-area intersection of (x0, y0, x1, y1) boxes.

    Both boxes must use the same coordinates and units. Edge/corner contact,
    empty boxes and inverted boxes have no intersection; no tolerance is applied.
    """
    x0 = max(float(left[0]), float(right[0]))
    y0 = max(float(left[1]), float(right[1]))
    x1 = min(float(left[2]), float(right[2]))
    y1 = min(float(left[3]), float(right[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def bbox_intersects(left: Sequence[float], right: Sequence[float]) -> bool:
    return bbox_intersection(left, right) is not None


def bbox_overlap_area(left: Sequence[float], right: Sequence[float]) -> float:
    return bbox_overlap_width(left, right) * bbox_overlap_height(left, right)


def subtract_bbox(rect, exclusion) -> list[tuple[float, float, float, float]]:
    """Partition the uncovered area without dropping narrow source-image strips."""
    overlap = bbox_intersection(rect, exclusion)
    if overlap is None:
        return [tuple(rect)]
    x0, y0, x1, y1 = rect
    ix0, iy0, ix1, iy1 = overlap
    return [box for box in ((x0, y0, x1, iy0), (x0, iy1, x1, y1),
                           (x0, iy0, ix0, iy1), (ix1, iy0, x1, iy1))
            if box[2] > box[0] and box[3] > box[1]]


def dedupe_boxes(boxes, *, ndigits: int = 3) -> list[tuple[float, float, float, float]]:
    return list({tuple(round(float(v), ndigits) for v in box): tuple(float(v) for v in box) for box in boxes}.values())
