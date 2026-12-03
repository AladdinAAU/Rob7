"""Selected X30 association and robust geometry, adapted for acquisition bundles.
No rays, automatic merging/deletion, rooms, thermal, VLM or legacy disk writes.
Source and selected methods are recorded in REUSE.json.
"""
from __future__ import annotations
import math
import threading
import numpy as np
from . import attributes as attr
from .config import SemanticMapConfig
from .datatypes import MapObject, FrameResult, ObjectView, Detection
from .vocabulary import Vocabulary

def box_of(pos: np.ndarray, size: np.ndarray, floor: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    half = np.maximum(np.asarray(size, float), floor) / 2.0
    return pos - half, pos + half


def box_iou(a_pos, a_size, b_pos, b_size) -> float:
    alo, ahi = box_of(a_pos, a_size)
    blo, bhi = box_of(b_pos, b_size)
    inter = np.maximum(0.0, np.minimum(ahi, bhi) - np.maximum(alo, blo))
    vi = float(np.prod(inter))
    vu = float(np.prod(ahi - alo) + np.prod(bhi - blo) - vi)
    return vi / vu if vu > 1e-12 else 0.0


def med_thr(mad: float, k: float) -> float:
    return max(k * mad * 1.4826, 0.05)


class SemanticMap:
    def __init__(self, cfg=None):
        self.cfg = cfg or SemanticMapConfig()
        self.vocab = Vocabulary(self.cfg)
        self.objects = {}
        self.next_id = 1
        self.now = -1.
        self.stats = {'created': 0}
        self.lock = threading.RLock()

    def visible_objects(self, include_tentative=False):
        allowed = {'confirmed','ambiguous'} | ({'tentative'} if include_tentative else set())
        return [o for o in self.objects.values() if self.status(o) in allowed]

    def attribute_list(self, obj):
        return [v for v in [obj.colour,*obj.vlm_attrs.values()] if v]

    def describe(self, obj, pose=None):
        return dict(id=obj.id,label=self.label(obj),status=self.status(obj),
                    position=obj.position.tolist(),size=obj.size.tolist(),caption=obj.caption,
                    attributes=self.attribute_list(obj),geometry_revision=obj.geometry_revision,
                    semantic_revision=obj.semantic_revision,last_seen=obj.last_seen)

    def process(self, detections, stamp, camera_position):
        if not math.isfinite(stamp) or stamp <= self.now:
            raise ValueError('non-increasing frame time')
        if len(self.objects) + len(detections) > 3000:
            raise ValueError('object capacity reached')
        result = FrameResult()
        old_ids = set(self.objects)
        self._associate(detections, stamp, camera_position, result)
        current = set(result.created + result.updated)
        # A reappearing compatible object outside the association gate is not proof
        # of a new physical instance. Preserve both hypotheses, without confirming either.
        for new_id in result.created:
            new = self.objects[new_id]
            for old_id in old_ids - current:
                old = self.objects[old_id]
                if self.vocab.compat(self.label(new), self.label(old)) == 2:
                    old.ambiguous = new.ambiguous = True
        for oid, obj in self.objects.items():
            obj.historical = oid not in current
        self.now = stamp
        return result

    def status(self, obj):
        if obj.historical:
            return 'historical'
        if obj.ambiguous:
            return 'ambiguous'
        return ('confirmed' if obj.n_obs >= self.required_obs(obj)
                and obj.mean_score >= self.required_score(obj) else 'tentative')

    def label(self, o: MapObject) -> str:
        if not o.votes:
            return 'object'
        return max(sorted(o.votes), key=lambda k: o.votes[k])

    def canon(self, o: MapObject) -> str:
        return self.vocab.canon(self.label(o))

    def required_obs(self, o: MapObject) -> int:
        cat = self.vocab.cat_cfg(self.label(o))
        base = cat.min_obs if cat.min_obs is not None else self.cfg.confirm.min_obs
        return base

    def required_score(self, o: MapObject) -> float:
        cat = self.vocab.cat_cfg(self.label(o))
        return cat.min_mean_score if cat.min_mean_score is not None else self.cfg.confirm.min_mean_score

    def confidence(self, o: MapObject) -> float:
        total = sum(o.votes.values()) or 1.0
        purity = max(o.votes.values(), default=0.0) / total
        c = o.mean_score * (1.0 - math.exp(-o.n_obs / 3.0)) * purity
        if o.bearing_only:
            c *= 0.6
        return float(min(max(c, 0.0), 1.0))

    def _gate(self, o: MapObject, d_ext: np.ndarray, dt: float) -> float:
        a = self.cfg.association
        cat = self.vocab.cat_cfg(self.label(o))
        if o.dynamic:
            base = cat.gate_m if cat.gate_m is not None else 1.0
            return min(self.cfg.dynamic.gate_max_m, base + self.cfg.dynamic.speed_max_mps * min(max(dt, 0.0), 2.0))
        if cat.gate_m is not None:
            g = cat.gate_m
        else:
            horiz = max(float(np.max(o.size[:2])), float(np.max(d_ext[:2])))
            g = min(max(a.gate_size_factor * horiz, a.gate_min_m), a.gate_max_m)
        if o.bearing_only:
            g = max(g, a.bearing_gate_m)
        return g

    def _predicted(self, o: MapObject, t: float) -> np.ndarray:
        if o.dynamic and o.moving:
            return o.position + o.velocity * min(max(t - o.last_seen, 0.0), 2.0)
        return o.position

    def _associate(self, depth: list[Detection], t: float, cam: np.ndarray, res: FrameResult) -> set[int]:
        a = self.cfg.association
        extra = {}  # Co-visible masks are separate observations; never proximity-deduplicate here.
        owner: dict[int, int] = {}
        pairs = []
        for i, d in enumerate(depth):
            ext = np.nan_to_num(d.extent, nan=0.0)
            for oid in sorted(self.objects):
                o = self.objects[oid]
                level = self.vocab.compat(d.label, self.label(o))
                dt = t - o.last_seen
                pred = self._predicted(o, t)
                dist = float(np.linalg.norm(d.centroid - pred))
                iou = box_iou(d.centroid, ext, o.position, o.size)
                gate = self._gate(o, ext, dt)
                cost = None
                if level == 2:
                    if dist <= gate or iou >= a.iou_assoc:
                        cost = min(dist / gate, 1.0 - iou)
                elif level == 1:
                    if (iou >= a.cross_label_iou or dist <= a.cross_label_dist_factor * gate) and o.n_3d >= 2:
                        cost = 0.5 + (1.0 - iou)
                elif o.n_3d >= 3 and iou >= a.cross_label_iou + 0.2 and not o.dynamic:
                    cost = 1.0 + (1.0 - iou)
                if cost is None:
                    continue
                cost *= 1.0 - 0.2 * math.exp(-max(dt, 0.0) / a.recency_tau_s)
                pairs.append((cost, i, oid))
        pairs.sort()
        # Competing similarly good matches are identity uncertainty, even when
        # deterministic one-to-one assignment can pick a numerical winner.
        for cost, i, oid in pairs:
            alternatives = [other for other in pairs if other[1] == i and other[2] != oid
                            and abs(other[0]-cost) < .05]
            if alternatives:
                self.objects[oid].ambiguous = True
        used_d, used_o, matched = set(), set(), set()
        for cost, i, oid in pairs:
            if i in used_d or oid in used_o:
                continue
            used_d.add(i)
            used_o.add(oid)
            self._update(self.objects[oid], depth[i], t, cam)
            owner[i] = oid
            matched.add(oid)
            res.updated.append(oid)
        for i, d in enumerate(depth):
            if i not in used_d:
                o = self._create(d, t, cam)
                owner[i] = o.id
                matched.add(o.id)
                res.created.append(o.id)
        for i, dups in extra.items():
            o = self.objects[owner[i]]
            for d in dups:
                o.votes[d.label] = o.votes.get(d.label, 0.0) + 0.5 * max(d.score, 1e-3)
        res.associations = owner
        return matched

    def _create(self, d: Detection, t: float, cam: np.ndarray) -> MapObject:
        o = MapObject(id=self.next_id, first_seen=t, last_seen=t)
        self.next_id += 1
        self.stats['created'] += 1
        o.dynamic = self.vocab.is_dynamic(d.label)
        o.position = d.centroid.astype(float).copy()
        o.size = np.nan_to_num(d.extent, nan=0.0).astype(float).copy()

        self.objects[o.id] = o
        self._update(o, d, t, cam)
        return o

    def _update(self, o: MapObject, d: Detection, t: float, cam: np.ndarray) -> None:
        a = self.cfg.association
        old_position,old_size,old_label=o.position.copy(),o.size.copy(),self.label(o)
        o.observation_id = d.observation_id
        if o.bearing_only:                                   # a depth sighting replaces the triangulated guess
            o.bearing_only = False
            o.hist.clear()
            o.n_3d = 0
        o.votes[d.label] = o.votes.get(d.label, 0.0) + max(d.score, 1e-3)
        o.last_seen = t

        o.point_count = int(d.point_count)
        counted = (t - o.last_counted) >= a.obs_min_dt_s or o.n_obs == 0
        if counted:
            o.last_counted = t
            o.n_obs += 1
            o.n_3d += 1
            o.score_sum += d.score
            w = math.sqrt(min(max(d.point_count, 1), 500)) * max(d.score, 0.05)
            o.hist.append((t, d.centroid.astype(float).copy(), np.nan_to_num(d.extent, nan=0.0).astype(float), w))
            if len(o.hist) > a.history:
                o.hist.pop(0)
            if o.dynamic:
                o.track.append((t, d.centroid.astype(float).copy()))
                o.track = [(ts, p) for ts, p in o.track if t - ts <= 3.0 * self.cfg.dynamic.window_s]
            self._refresh_geometry(o)

        # Observation/state revisions advance independently. Identical geometry
        # must not invalidate a retained view merely because it was seen again.
        # 1e-9 m ignores floating arithmetic only, not physical motion/noise.
        if (o.geometry_revision==0 or self.label(o)!=old_label
                or not np.allclose(d.centroid,o.latest_position,atol=1e-9,rtol=0)
                or not np.allclose(d.extent,o.latest_extent,atol=1e-9,rtol=0)
                or not np.allclose(o.position,old_position,atol=1e-9,rtol=0)
                or not np.allclose(o.size,old_size,atol=1e-9,rtol=0)):
            o.geometry_revision+=1
        else:
            # The public revision identifies exact exported geometry. Robust averaging
            # can introduce sub-nanometre arithmetic drift on identical observations;
            # keep the prior values rather than changing bytes under the same revision.
            o.position=old_position
            o.size=old_size
        o.latest_position=d.centroid.copy()
        o.latest_extent=d.extent.copy()
        if d.crop:
            rgb=attr.decode_jpeg(d.crop)
            if rgb is not None:
                phash=int(attr.ahash(rgb));colour=attr.dominant_colour(d.crop)
                # Initial appearance heuristic, not calibrated reidentification.
                if (o.visual_revision==0 or (phash^o.latest_phash).bit_count()>8
                        or o.latest_colour and colour and o.latest_colour!=colour):
                    o.visual_revision+=1
                o.latest_phash,o.latest_colour=phash,colour
        self._maybe_add_view(o, d, cam, t)

    def _refresh_geometry(self, o: MapObject) -> None:
        a = self.cfg.association
        if not o.hist:
            return
        pos = np.array([h[1] for h in o.hist])
        ext = np.array([h[2] for h in o.hist])
        w = np.array([h[3] for h in o.hist])
        if o.dynamic:
            o.position = pos[-2:].mean(axis=0) if len(pos) > 1 else pos[-1]
            self._update_motion(o)
        else:
            if len(pos) >= 4:
                med = np.median(pos, axis=0)
                dist = np.linalg.norm(pos - med, axis=1)
                mad = np.median(dist) + 1e-3
                keep = dist <= med_thr(mad, a.position_trim)
                if not keep[-1]:
                    o.ambiguous=True  # A supported new position was rejected by the static robust estimate.
                if keep.sum() >= 2:
                    pos, w, ext = pos[keep], w[keep], ext[keep]
            o.position = (pos * w[:, None]).sum(axis=0) / w.sum()
        o.size = np.percentile(ext, a.size_percentile, axis=0)

    def _update_motion(self, o: MapObject) -> None:
        dyn = self.cfg.dynamic
        if len(o.track) < 3:
            return
        t_end = o.track[-1][0]
        window = [(ts, p) for ts, p in o.track if t_end - ts <= dyn.window_s]
        if len(window) < 3 or window[-1][0] - window[0][0] < 0.5:
            return
        ts = np.array([w[0] for w in window])
        ps = np.array([w[1] for w in window])
        tc = ts - ts.mean()
        vel = (tc[:, None] * (ps - ps.mean(axis=0))).sum(axis=0) / max((tc ** 2).sum(), 1e-9)   # LS slope
        speed = float(np.linalg.norm(vel[:2]))
        o.velocity = np.array([vel[0], vel[1], 0.0])
        o.moving = speed > dyn.moving_speed_mps

    def _maybe_add_view(self, o: MapObject, d: Detection, cam: np.ndarray, t: float) -> None:
        vc = self.cfg.views
        if not d.crop:
            return
        x1, y1, x2, y2 = d.box_xyxy
        area = max(0, x2 - x1) * max(0, y2 - y1)
        pre = d.score * math.sqrt(max(area, 1.0)) / 100.0
        changed=not any(v.evidence.get('visual_revision',0)==o.visual_revision and
                        v.evidence.get('geometry_revision',0)==o.geometry_revision for v in o.views)
        if not changed and len(o.views) >= vc.per_object and pre < 0.7 * min(v.quality for v in o.views):
            return                                         # cannot beat the stored views: skip the decode
        rgb = attr.decode_jpeg(d.crop)
        if rgb is None or min(rgb.shape[:2]) < 1:
            return
        if area <= 0:
            area = rgb.shape[0] * rgb.shape[1]
        q = attr.view_quality(d.score, area, attr.sharpness(rgb), vc.sharpness_weight)
        view = ObjectView(jpeg=d.crop, quality=q, camera_position=np.asarray(cam, float).copy(), stamp=t,
                          phash=attr.ahash(rgb), size_px=(rgb.shape[1], rgb.shape[0]),
                          observation_id=d.observation_id,
                          evidence=dict(d.evidence, low_resolution=min(rgb.shape[:2]) < vc.min_crop_px, object_id=o.id, geometry_revision=o.geometry_revision,
                                        visual_revision=o.visual_revision))
        self._insert_view(o, view)

    def _insert_view(self, o: MapObject, view: ObjectView) -> None:
        vc = self.cfg.views
        target = o.position
        new_dir = view.direction_from(target)
        similar = [v for v in o.views if
                   math.degrees(math.acos(float(np.clip(v.direction_from(target) @ new_dir, -1, 1)))) < vc.min_separation_deg]
        if similar:
            best_similar = max(similar, key=lambda v: v.quality)
            refresh=(view.stamp-best_similar.stamp>=5. and view.quality>=.7*best_similar.quality)
            if (view.quality <= best_similar.quality and not refresh and
                    best_similar.evidence.get('geometry_revision',0)==o.geometry_revision and
                    best_similar.evidence.get('visual_revision',0)==o.visual_revision):
                return
            o.views = [v for v in o.views if all(v is not old for old in similar)]
        o.views.append(view)
        o.views.sort(key=lambda v: (v.evidence.get('geometry_revision',0)==o.geometry_revision,
                                   v.evidence.get('visual_revision',0)==o.visual_revision,v.quality),reverse=True)
        del o.views[vc.per_object:]
        self._refresh_colour(o)

    def best_view(self, o: MapObject) -> ObjectView | None:
        return o.views[0] if o.views else None

    def _refresh_colour(self, o: MapObject) -> None:
        bv = self.best_view(o)
        if bv is None or bv.phash == o.colour_key:
            return
        o.colour = attr.dominant_colour(bv.jpeg, self.cfg.colors or None)
        o.colour_key = bv.phash

