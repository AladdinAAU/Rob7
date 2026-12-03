"""Selected X30 association settings; no framework config discovery."""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class AssociationCfg:
    gate_min_m: float = 0.35            # smallest association radius (small objects)
    gate_max_m: float = 1.5             # largest association radius (large objects)
    gate_size_factor: float = 0.6       # gate = factor * horizontal extent (clipped to the limits above)
    bearing_gate_m: float = 1.5         # gate for a depth detection against a triangulated (bearing) object
    iou_assoc: float = 0.30             # boxes overlapping at least this much match regardless of distance
    cross_label_iou: float = 0.50       # different-label detections this much on top of an object vote for it
    cross_label_dist_factor: float = 0.5   # ... or closer than this fraction of the gate (same category only)
    recency_tau_s: float = 5.0          # small cost bonus for recently seen candidates
    history: int = 40                   # 3D observations kept per object for the robust position/size estimate
    obs_min_dt_s: float = 0.25          # observations closer in time than this count once (frames are correlated)
    min_points: int = 5                 # lidar points under the mask needed for a 3D observation
    max_extent_m: float = 6.0           # larger than this is a segmentation failure (floor, wall) -> ignored
    position_trim: float = 2.5          # observations farther than this many MADs from the median are dropped
    size_percentile: float = 80.0       # partial views under-estimate the size, so use a high percentile


@dataclass
class ConfirmCfg:
    min_obs: int = 4                    # counted observations needed before an object is reported
    min_mean_score: float = 0.30        # mean detector score needed


@dataclass
class DynamicCfg:
    speed_max_mps: float = 1.6          # association gate grows with speed_max * dt
    gate_max_m: float = 2.5
    moving_speed_mps: float = 0.30      # faster than this over the window = "moving"
    window_s: float = 2.0
    ttl_moving_s: float = 10.0          # a moving object is dropped this long after it was last seen
    ttl_static_s: float = 120.0         # a dynamic-class object that stands still is kept longer
    merge_dist_m: float = 0.5


@dataclass
class ViewsCfg:
    per_object: int = 3                 # distinct views stored per object
    min_separation_deg: float = 30.0    # views must differ in viewing direction by this much
    min_crop_px: int = 24               # smaller crops are useless for a VLM
    sharpness_weight: float = 0.3       # weight of the Laplacian variance term in the view quality


@dataclass
class CategoryCfg:
    labels: list[str] = field(default_factory=list)
    dynamic: bool = False
    min_obs: int | None = None
    min_mean_score: float | None = None
    gate_m: float | None = None         # fixed gate (overrides the size-based one)
    min_points: int | None = None
    max_extent_m: float | None = None
    min_height_m: float | None = None   # flatter detections are floor patches / shadows
    color: list[int] = field(default_factory=lambda: [60, 60, 200])   # RGB for markers and the annotated map


@dataclass
class RelationsCfg:
    near_m: float = 1.2                 # near: closer than this plus half the sizes
    on_tol_m: float = 0.25              # vertical gap tolerance for on-top-of / under
    on_overlap: float = 0.3             # fraction of the smaller footprint that must overlap for on/under
    between_tol_m: float = 0.5          # lateral distance to the segment for "between"
    front_back_deg: float = 45.0        # egocentric sector half-angle for front/behind
    radius_m: float = 4.0


@dataclass
class SemanticMapConfig:
    association: AssociationCfg = field(default_factory=AssociationCfg)
    confirm: ConfirmCfg = field(default_factory=ConfirmCfg)
    dynamic: DynamicCfg = field(default_factory=DynamicCfg)
    views: ViewsCfg = field(default_factory=ViewsCfg)
    synonyms: list = field(default_factory=list)
    categories: dict = field(default_factory=dict)
    colors: dict = field(default_factory=dict)
    relations: RelationsCfg = field(default_factory=RelationsCfg)


@dataclass
class VlmCfg:
    # Reserved caps for explicit injected calls, not measured model token usage.
    max_calls_total: int = 2000
    max_completion_tokens_total: int = 400000
    max_calls_per_min: int = 20
    min_interval_s: float = 0.
