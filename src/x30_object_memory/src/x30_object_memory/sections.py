"""Coarse stable tiles and bounded scene evidence, from measured RGB/LiDAR overlap."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import copy
import math
import numpy as np
from x30_semantic_map.attributes import ahash, sharpness
from .contract import canonical, digest, identifier


# Camera-visible measured surface voxels; no ray filling or free-space inference.
def coverage(points_map, camera_position, voxel_size_m=.2, distance_m=5., max_voxels=4096):
    if not all(math.isfinite(v) and v > 0 for v in (voxel_size_m, distance_m)):
        raise ValueError('invalid visible-voxel geometry')
    points = np.asarray(points_map, dtype=float)
    camera = np.asarray(camera_position,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or camera.shape!=(3,) or not np.isfinite(points).all() or not np.isfinite(camera).all():
        raise ValueError('coverage requires finite map points and acquisition camera pose')
    points = points[np.linalg.norm(points-camera, axis=1) <= distance_m]
    indices = np.unique(np.floor(points/voxel_size_m).astype(np.int64), axis=0)
    if len(indices) > max_voxels:
        raise ValueError('visible voxel capacity exceeded; increase voxel size or reduce coverage distance')
    return dict(frame='map', voxel_size_m=voxel_size_m, origin_map_xyz=[0.,0.,0.],
                distance_m=distance_m, scope='camera_visible_surface_returns', indices=indices.tolist())


@dataclass(frozen=True)
class SectionGrid:
    map_epoch: str
    revision: str = 'grid1'
    tile_size_m: float = 3.
    anchor_x: float = 0.
    anchor_y: float = 0.
    anchor_yaw: float = 0.
    voxel_size_m: float = .2
    coverage_distance_m: float = 5.
    min_new_voxels: int = 20

    def __post_init__(self):
        identifier(self.map_epoch); identifier(self.revision)
        if not all(math.isfinite(x) for x in (self.tile_size_m,self.anchor_x,self.anchor_y,self.anchor_yaw)) or self.tile_size_m <= 0:
            raise ValueError('invalid section grid')
        if any(not math.isfinite(v) or v <= 0 for v in (self.voxel_size_m,self.coverage_distance_m)) or type(self.min_new_voxels) is not int or self.min_new_voxels < 1:
            raise ValueError('invalid viewpoint coverage settings')

    def coordinates(self, xy):
        points = np.asarray(xy, dtype=float)
        c, s = math.cos(self.anchor_yaw), math.sin(self.anchor_yaw)
        delta = points - [self.anchor_x,self.anchor_y]
        local = delta @ np.array([[c,-s],[s,c]])
        return np.floor(local/self.tile_size_m).astype(np.int64)

    def key(self, coordinates):
        x,y = coordinates
        return f'{self.map_epoch}:{self.revision}:{int(x)}:{int(y)}'

    def section(self, xy):
        return self.key(self.coordinates(xy))


def update_sections(previous, grid, *, manifest, observation_id, jpeg, bgr, points_map,
                    pixels, objects, max_frames=128, max_sections=4096, cooldown_ns=5_000_000_000, object_boxes=None, object_geometry=None):
    """No ray filling: only supported visible returns establish partial coverage.

    Limits apply to live frame metadata and tiles. Store quota also covers previous
    generation blobs and temporary writes. Eviction clears refs before blob GC.
    """
    if not 1 <= max_frames <= 128 or not 1 <= max_sections <= 4096 or cooldown_ns < 0:
        raise ValueError('invalid section retention bounds')
    sections = copy.deepcopy(previous.get('sections', {})) if previous else {}
    frames = copy.deepcopy(previous.get('frames', {})) if previous else {}
    matrix = np.array(manifest['T_map_camera']['matrix']).reshape(4,4)
    visible = coverage(points_map, matrix[:3,3],grid.voxel_size_m,grid.coverage_distance_m)
    previous_voxels = {tuple(cell) for frame in frames.values()
                       for cell in frame.get('visible_voxels',{}).get('indices',[])}
    novel_count = len({tuple(cell) for cell in visible['indices']} - previous_voxels)
    camera_section = grid.section(matrix[:2,3])
    coords = grid.coordinates(points_map[:,:2])
    observed = {}
    dropped_sections = 0
    if len(coords):
        unique, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
        for i,(coord,count) in enumerate(zip(unique,counts)):
            if count < 5:
                continue
            key = grid.key(coord)
            if key not in sections and len(sections) >= max_sections:
                dropped_sections += 1
                continue
            selected = inverse == i
            uv = pixels[selected]
            xy = points_map[selected,:2]
            observed[key] = dict(support_count=int(count),
                                 pixel_bbox=[int(uv[:,0].min()),int(uv[:,1].min()),
                                             int(uv[:,0].max()+1),int(uv[:,1].max()+1)],
                                 surface_bounds_xy=[xy.min(axis=0).tolist(),xy.max(axis=0).tolist()])
            entry = sections.setdefault(key, dict(coordinates=coord.tolist(),primary_frame_id=None))
            entry.update(last_seen_ns=manifest['stamp_ns'],coverage='partial_measured_returns',
                         last_support=observed[key])
    quality = sharpness(bgr[:,:,::-1])
    perceptual = int(ahash(bgr[:,:,::-1]))
    current_blob=digest(jpeg)
    retained = []
    for key,support in observed.items():
        old = frames.get(sections[key]['primary_frame_id'])
        if old:
            if manifest['stamp_ns']-old['stamp_ns'] < cooldown_ns:
                continue
            old_support = old['observed_sections'][key]['support_count']
            identical=current_blob==old['blob']
            if not identical and quality <= old['sharpness']*1.05 and support['support_count'] <= old_support*1.2:
                continue
            if (not identical and perceptual == old['phash'] and support['support_count'] <= old_support*1.2
                    and quality <= old['sharpness']*1.2):
                continue
        if quality < 1.:
            continue
        retained.append(key)
    blobs = {}
    voxel_novelty = novel_count >= grid.min_new_voxels and quality >= 1.
    if retained or voxel_novelty:
        blob = digest(jpeg)
        frame_id = digest(canonical([observation_id,blob,manifest['T_map_camera']]))
        frames[frame_id] = dict(id=frame_id,blob=blob,kind='scene',observation_id=observation_id,
            stamp_ns=manifest['stamp_ns'],clock_domain=manifest['clock_domain'],
            clock_epoch=manifest['clock_epoch'],map_epoch=manifest['map_epoch'],
            camera_section_id=camera_section,observed_sections=observed,
            acquisition_T_map_camera=manifest['T_map_camera'],calibration=manifest['calibration'],
            objects=[dict(id=o['id'],geometry_revision=o['geometry_revision'],visual_revision=o['visual_revision'])
                     for o in objects if o['observation_id']==observation_id],
            sharpness=float(quality),phash=perceptual,available=True)
        frames[frame_id].update(visible_voxels=visible, novel_voxel_count=novel_count,
            selection_reason='new_visible_voxels' if voxel_novelty else 'section_representative',
            object_boxes=object_boxes or {}, object_geometry=object_geometry or {})
        for key in retained:
            sections[key]['primary_frame_id'] = frame_id
            sections[key].pop('eviction_reason',None)
        blobs[blob] = jpeg
    live = {s['primary_frame_id'] for s in sections.values() if s['primary_frame_id']}
    live.update(key for key,frame in frames.items() if frame.get('selection_reason')=='new_visible_voxels')
    frames = {k:v for k,v in frames.items() if k in live}
    while len(frames) > max_frames or sum(len(f.get('visible_voxels',{}).get('indices',[])) for f in frames.values()) > 80000:
        victim = min(frames,key=lambda k:(frames[k]['stamp_ns'],k))
        del frames[victim]
        for section in sections.values():
            if section['primary_frame_id']==victim:
                section.update(primary_frame_id=None,eviction_reason='live_frame_limit')
    blobs = {key:value for key,value in blobs.items() if any(f['blob']==key for f in frames.values())}
    return dict(section_grid=asdict(grid),sections=sections,frames=frames,
                last_camera_section_id=camera_section,last_observed_section_ids=sorted(observed),
                section_stats=dict(dropped_new_sections=dropped_sections,
                                   observed_sections=len(observed),retained_frame_count=len(frames))),blobs
