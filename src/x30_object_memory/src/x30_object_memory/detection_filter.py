"""Drop detections that only add noise to the object memory.

The prompt-free detector names thousands of things, including room structure ("kitchen floor", "reveal") and scene words
("sauna"), and returns the same mask under several labels. Applied to every frame before anything is lifted to 3D.
"""
import re

import numpy as np

MIN_MASK_FRACTION = 0.002   # of the image: smaller masks hold too few lidar points to place an object
MAX_MASK_FRACTION = 0.5     # larger masks are walls and floors, not objects
DUPLICATE_IOU = 0.6         # two masks this alike are one thing; keep the higher score
# room structure and scene words; edit this list to taste
IGNORED = re.compile(r"\b(floors?|ceilings?|walls?|ground|baseboards?|skirting|moldings?|reveals?|rooms?|hallway|corridor|"
                     r"interior|sauna|lobby)\b", re.I)


def filter_instances(instances, shape):
    """instances: objects with .label, .score and a full-resolution boolean .mask; shape: (height, width) of the image."""
    area = shape[0] * shape[1]
    kept, small = [], []
    for inst in sorted(instances, key=lambda i: -i.score):
        px = int(inst.mask.sum())
        if not MIN_MASK_FRACTION * area <= px <= MAX_MASK_FRACTION * area or IGNORED.search(inst.label):
            continue
        reduced = inst.mask[::4, ::4]                 # a quarter of the resolution is plenty for an overlap test
        if any(np.logical_and(reduced, k).sum() / max(np.logical_or(reduced, k).sum(), 1) >= DUPLICATE_IOU for k in small):
            continue
        kept.append(inst)
        small.append(reduced)
    return kept
