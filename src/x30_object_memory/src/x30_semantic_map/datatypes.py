"""Reduced X30 containers for the selected association/crop methods."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


def v3():
    return np.zeros(3)


@dataclass
class Detection:
    label: str
    score: float
    centroid: np.ndarray
    extent: np.ndarray
    point_count: int
    observation_id: str
    crop: bytes = b''
    box_xyxy: tuple = (0, 0, 0, 0)
    evidence: dict = field(default_factory=dict)


@dataclass(eq=False)
class ObjectView:
    jpeg: bytes
    quality: float
    camera_position: np.ndarray
    stamp: float
    phash: int = 0
    size_px: tuple = (0, 0)
    observation_id: str = ''
    evidence: dict = field(default_factory=dict)

    def direction_from(self, target):
        delta = np.asarray(target) - self.camera_position
        norm = np.linalg.norm(delta)
        return delta / norm if norm > 1e-9 else np.array([1., 0., 0.])


@dataclass
class MapObject:
    id: int
    first_seen: float
    last_seen: float
    votes: dict = field(default_factory=dict)
    n_obs: int = 0
    n_3d: int = 0
    score_sum: float = 0.
    hist: list = field(default_factory=list)
    position: np.ndarray = field(default_factory=v3)
    size: np.ndarray = field(default_factory=v3)
    latest_position: np.ndarray = field(default_factory=v3)
    latest_extent: np.ndarray = field(default_factory=v3)
    point_count: int = 0
    last_counted: float = -1e9
    bearing_only: bool = False
    dynamic: bool = False
    moving: bool = False
    velocity: np.ndarray = field(default_factory=v3)
    track: list = field(default_factory=list)
    views: list = field(default_factory=list)
    colour: str = ''
    colour_key: int = -1
    geometry_revision: int = 0
    visual_revision: int = 0
    latest_phash: int = -1
    latest_colour: str = ''
    observation_id: str = ''
    ambiguous: bool = False
    historical: bool = False
    caption: str = ''
    vlm_attrs: dict = field(default_factory=dict)
    semantic_revision: int = 0
    semantic_geometry_revision: int = 0
    semantic_history: list = field(default_factory=list)

    @property
    def mean_score(self):
        return self.score_sum / max(self.n_obs, 1)


@dataclass
class FrameResult:
    created: list = field(default_factory=list)
    updated: list = field(default_factory=list)
    associations: dict = field(default_factory=dict)
