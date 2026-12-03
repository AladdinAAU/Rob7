"""Offboard geometry/memory with injected segmentation; no default model endpoint.

Single writer, synchronous durable ACK. HTTP is loopback-only for CPU/mock use;
production TLS ingress and model deployment are deliberately not wired yet.
"""
from __future__ import annotations
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
import time
import cv2
import numpy as np
from x30_perception.camera_model import CameraModel, apply
from x30_perception.lidar_projector import ProjectorParams, project_points, lift_mask
from x30_semantic_map.datatypes import Detection, MapObject, ObjectView
from x30_semantic_map.semantic_map import SemanticMap
from .contract import MAX_WIRE, canonical, digest, unpack
from .store import Store
from .sections import SectionGrid, update_sections
from .continuous_frames import update_frames
from .frame_archive import FrameArchive


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def _dump(core):
    objects, crops = [], {}
    for obj in core.objects.values():
        row = {f.name: _plain(getattr(obj, f.name)) for f in fields(obj) if f.name != 'views'}
        row.update(label=core.label(obj), status=core.status(obj), position_source='lidar_visible_surface',
                   semantic_revision=obj.semantic_revision)
        row['views'] = []
        for view in obj.views:
            key = digest(view.jpeg)
            crops[key] = view.jpeg
            row['views'].append({'blob': key, 'quality': view.quality, 'stamp': view.stamp,
                                 'camera_position': view.camera_position.tolist(), 'phash': view.phash,
                                 'size_px': list(view.size_px), 'observation_id': view.observation_id,
                                 'evidence': view.evidence,
                                 'available': True})
        objects.append(row)
    return objects, crops


def _restore(state, store):
    core = SemanticMap()
    if state is None:
        return core
    core.now, core.next_id = state['last_stamp_ns']/1e9, state['next_id']
    for row in state['objects']:
        names = {f.name for f in fields(MapObject)} - {'views'}
        obj = MapObject(**{k: row[k] for k in names if k in row})
        if type(obj.id) is not int or obj.id < 1 or obj.id in core.objects or obj.id >= core.next_id:
            raise ValueError('invalid persisted object ID')
        for name in ('position', 'size', 'velocity','latest_position','latest_extent'):
            value = np.asarray(getattr(obj, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('invalid persisted geometry')
            setattr(obj, name, value)
        obj.hist = [(t, np.array(p), np.array(e), w) for t, p, e, w in obj.hist]
        obj.track = [(t, np.array(p)) for t, p in obj.track]
        for view in row['views']:
            jpeg = store.read_crop(view['blob'])
            if jpeg is not None:
                obj.views.append(ObjectView(jpeg, view['quality'], np.array(view['camera_position']),
                                            view['stamp'], view['phash'], tuple(view['size_px']),
                                            view['observation_id'], view['evidence']))
        core.objects[obj.id] = obj
    return core


class Memory:
    """One configured robot/map/localization+clock epoch per store.

    Session is pinned by the first committed bundle. Rebinding/resetting needs a
    new store/epoch; no remote reset endpoint can reactivate old coordinates.
    now_ns must use the configured capture clock (explicitly injected for sim).
    """
    def __init__(self, root, detector, *, robot_id, map_id, map_epoch,
                 localization_revision, clock_domain, clock_epoch, now_ns,
                 quota_bytes=8*1024**3, fault=lambda stage: None,
                 section_grid=None, max_frames=128, max_sections=4096, frame_policy="continuous",
                 query_client=None, model_version='mock-or-disabled', prompt_version='evidence-v3-no-self-relations'):
        if detector is None or not callable(detector) or not callable(now_ns):
            raise ValueError('explicit detector and acquisition clock required')
        self.binding = dict(robot_id=robot_id, map_id=map_id, map_epoch=map_epoch,
                            localization_revision=localization_revision,
                            clock_domain=clock_domain, clock_epoch=clock_epoch)
        self.store = Store(root, quota_bytes, fault)
        self.detector, self.now_ns = detector, now_ns
        self.lock = threading.Lock()
        self.poisoned = False
        saved_grid = self.store.state.get('section_grid') if self.store.state else None
        self.section_grid = section_grid or (SectionGrid(**saved_grid) if saved_grid else SectionGrid(map_epoch))
        if (self.section_grid.map_epoch != map_epoch or
                saved_grid and SectionGrid(**saved_grid).__dict__ != self.section_grid.__dict__):
            raise ValueError('section grid changed within map epoch')
        self.max_frames,self.max_sections=max_frames,max_sections
        if frame_policy not in ("continuous", "sections"):
            raise ValueError("invalid frame policy")
        self.frame_policy=frame_policy
        self.archive=FrameArchive(self.store.root.with_name(self.store.root.name+"_capture_archive"))
        if self.store.state is not None and self.store.state['binding'] != self.binding:
            raise ValueError('stored map/clock binding differs')
        _restore(self.store.state, self.store)  # Validate in temporary memory before serving.
        from x30_semantic_map.annotator import Annotator
        self.annotator=Annotator(self,query_client,model_version=model_version,prompt_version=prompt_version)

    def query(self, request):
        return self.annotator.find(request)

    def _fresh(self, m):
        if any(m[k] != v for k, v in self.binding.items()):
            raise ValueError('wrong robot/map/localization/clock epoch')
        now = self.now_ns()
        if not m['stamp_ns'] <= now < m['expires_ns']:
            raise ValueError('future or expired observation')

    def accept(self, wire):
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError('memory writer busy')
        try:
            if self.poisoned:
                raise RuntimeError('publication failed; reopen store before accepting work')
            bundle = unpack(wire)
            m, state = bundle.manifest, self.store.state
            self._fresh(m)
            if state is not None:
                if state['session_id'] != m['session_id']:
                    raise ValueError('capture session changed; explicit epoch rebind required')
                receipt = state['receipts'].get(str(m['sequence']))
                if receipt:
                    if receipt['sha256'] != bundle.sha256:
                        raise ValueError('observation ID conflicts with previous bytes')
                    return dict(receipt, status='duplicate')
                if m['sequence'] <= state['last_sequence'] or m['stamp_ns'] <= state['last_stamp_ns']:
                    raise ValueError('stale observation sequence/time')
            bgr = cv2.imdecode(np.frombuffer(bundle.parts[0], np.uint8), cv2.IMREAD_COLOR)
            c = m['calibration']
            if bgr is None or bgr.shape[:2] != (c['height'], c['width']):
                raise ValueError('JPEG decode/dimension failure')
            camera = CameraModel.from_camera_info(c['width'], c['height'], c['K'], c['D'], c['distortion_model'])
            points = []
            for scan, data in zip(m['scans'], bundle.parts[1:]):
                xyz = np.frombuffer(data, dtype='<f4').reshape(-1, 3)
                if not np.isfinite(xyz).all():
                    raise ValueError('nonfinite LiDAR points')
                points.append(apply(np.array(scan['T_camera_lidar']['matrix']).reshape(4, 4), xyz))
            params = ProjectorParams()
            projected = project_points(camera, np.concatenate(points), params)
            instances = self.detector(bgr.copy())
            if not isinstance(instances, list) or len(instances) > 100:
                raise ValueError('detector result count/type')
            T = np.array(m['T_map_camera']['matrix']).reshape(4, 4)
            detections, unsupported = [], []
            seen_masks = set()
            for inst in instances:
                label, score = inst['label'], inst['score']
                if not isinstance(label, str) or not 1 <= len(label) <= 120 or type(score) not in (int, float) or not np.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError('invalid detector label/score')
                mask = np.asarray(inst['mask'])
                if mask.dtype != np.bool_ or mask.shape != bgr.shape[:2] or not mask.any():
                    raise ValueError('invalid segmentation mask')
                signature = (label, digest(mask.tobytes()))
                if signature in seen_masks:
                    continue
                seen_masks.add(signature)
                lift = lift_mask(projected, mask, camera, params, T)
                if lift.bearing_only:
                    unsupported.append({'label': label, 'position': None,
                                        'bearing': (T[:3, :3] @ lift.bearing_cam).tolist(),
                                        'reason': lift.reason, 'point_count': lift.n_points,
                                        'observation_id': bundle.observation_id})
                    continue
                if np.max(lift.extent) > 6.:
                    raise ValueError('object extent exceeds uncalibrated 6m limit')
                ys, xs = np.nonzero(mask)
                x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)
                crop = bgr[y1:y2, x1:x2]
                scale = min(1., 256/max(crop.shape[:2]))
                if scale < 1:
                    crop = cv2.resize(crop, (max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))))
                ok, jpeg = cv2.imencode('.jpg', crop)
                if not ok:
                    raise ValueError('crop encode failed')
                evidence = dict(calibration_id=c['id'], calibration_revision=c['revision'],
                                detector=getattr(self.detector,'provenance',{'backend':'injected_masks'}),
                                calibration=c,
                                calibration_sha256=digest(canonical(c)), clock_domain=m['clock_domain'],
                                clock_epoch=m['clock_epoch'], map_epoch=m['map_epoch'],
                                acquisition_T_map_camera=m['T_map_camera'], stamp_ns=m['stamp_ns'],
                                source_box_xyxy=[x1,y1,x2,y2], source_rgb_sha256=digest(bundle.parts[0]),
                                mask_sha256=digest(mask.tobytes()), inliers=lift.n_used,
                                points_in_mask=lift.n_points,
                                surface_spread_m=np.std(apply(T,lift.points_cam),axis=0).tolist(),
                                uncertainty='support/spread only; not calibrated covariance')
                detections.append(Detection(label, score, lift.centroid, lift.extent, lift.n_used,
                                             bundle.observation_id, jpeg.tobytes(), (x1, y1, x2, y2), evidence))
            self._fresh(m)  # Detector latency cannot extend acquisition validity.
            core = _restore(state, self.store)
            association = core.process(detections, m['stamp_ns']/1e9, T[:3, 3])
            objects, crops = _dump(core)
            revision = 1 if state is None else state['revision']+1
            receipt = dict(observation_id=bundle.observation_id, sha256=bundle.sha256,
                           status='accepted', processing_status='applied', revision=revision,
                           map_id=m['map_id'], map_epoch=m['map_epoch'], session_id=m['session_id'],
                           expires_ns=m['expires_ns'])
            receipts = dict(state['receipts']) if state else {}
            receipts[str(m['sequence'])] = receipt
            receipts = dict(sorted(receipts.items(), key=lambda x: int(x[0]))[-128:])
            snapshot = dict(schema=1, binding=self.binding, session_id=m['session_id'], revision=revision,
                            map_id=m['map_id'], map_epoch=m['map_epoch'], expires_ns=m['expires_ns'],
                            last_sequence=m['sequence'], last_stamp_ns=m['stamp_ns'], next_id=core.next_id,
                            objects=objects, unsupported=unsupported, receipts=receipts,
                            semantic_relationships=state.get('semantic_relationships',[]) if state else [],
                            calibration=c, acquisition_T_map_camera=m['T_map_camera'])
            if self.frame_policy == "continuous":
                self.archive.save(m,bundle.parts[0], objects=[dict(id=o["id"],geometry_revision=o["geometry_revision"]) for o in objects if o["observation_id"]==bundle.observation_id])
            update = update_sections if self.frame_policy == "sections" else update_frames
            args = (state,self.section_grid) if self.frame_policy == "sections" else (state,)
            extra = dict(pixels=np.column_stack([projected.u,projected.v]),max_sections=self.max_sections) if self.frame_policy == "sections" else {}
            section_state,frames = update(*args,**extra,manifest=m,
                observation_id=bundle.observation_id,jpeg=bundle.parts[0],bgr=bgr,
                points_map=apply(T,projected.xyz),
                objects=objects,max_frames=self.max_frames,
                object_boxes={str(oid):detections[index].evidence['source_box_xyxy']
                              for index,oid in association.associations.items()},
                object_geometry={str(oid):dict(position=detections[index].centroid.tolist(),
                    size=detections[index].extent.tolist(),stamp_ns=m['stamp_ns'],source='mask_lidar_visible_surface')
                    for index,oid in association.associations.items()})
            snapshot.update(section_state)
            try:
                self.store.commit(snapshot, crops, frames)
            except Exception:
                self.poisoned = True
                raise
            return receipt
        finally:
            self.lock.release()

    def objects(self):
        with self.lock:
            if self.poisoned:
                raise RuntimeError('store must be reopened')
            state = self.store.state
            if state is None:
                return {'revision': 0, 'objects': []}
            # Never expose mutable store state or stale images as current evidence.
            result = json.loads(canonical(state))
            now = self.now_ns()
            stale = not state['last_stamp_ns'] <= now < state['expires_ns']
            result['result_status'] = 'stale' if stale else 'available'
            availability={}
            def available(directory,blob):
                key=(directory,blob)
                if key not in availability:availability[key]=self.store.read_media(directory,blob) is not None
                return availability[key]
            for obj in result['objects']:
                if stale:
                    obj['status'] = 'historical'
                history=obj.get('semantic_history',[])
                supports=history[-1].get('supporting_evidence',[]) if history else []
                recent=any(0 <= now-e['stamp_ns']<10_000_000_000 and
                    any(o['id']==obj['id'] and o['geometry_revision']==obj['geometry_revision'] and
                        o.get('visual_revision',0)==obj.get('visual_revision',0) for o in e['objects'])
                    and available('crops' if e['kind']=='crop' else 'frames',e['blob']) for e in supports)
                obj['semantic_status']=('none' if not obj.get('semantic_revision') else
                    'current' if recent and not stale and not obj['historical'] and
                    obj.get('semantic_geometry_revision')==obj['geometry_revision'] else 'historical')
                for view in obj['views']:
                    view['available'] = available('crops',view['blob'])
            for frame in result.get('frames',{}).values():
                frame['available']=available('frames',frame['blob'])
            revisions={str(o['id']):o['geometry_revision'] for o in result['objects']}
            for relationship in result.get('semantic_relationships',[]):
                relationship['historical']=(stale or relationship['historical'] or any(
                    revisions.get(k)!=v for k,v in relationship['geometry_revisions'].items()))
            return result


def make_http_server(memory, token, port=0, *, host='127.0.0.1', tls_cert=None, tls_key=None):
    """Loopback mock/local transport only. No model or external network startup."""
    if not isinstance(token, str) or len(token) < 16:
        raise ValueError('explicit token of at least 16 characters required')
    if host not in ('127.0.0.1','localhost','::1') and not (tls_cert and tls_key):
        raise ValueError('non-loopback memory service requires TLS certificate and key')
    if bool(tls_cert)!=bool(tls_key):
        raise ValueError('TLS requires both certificate and key')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(5.)

        def respond(self, status, payload):
            body = canonical(payload)
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_body(self,length):
            deadline=time.monotonic()+5.
            body=bytearray()
            while len(body)<length:
                left=deadline-time.monotonic()
                if left<=0:
                    raise TimeoutError('request body deadline')
                self.connection.settimeout(left)
                chunk=self.rfile.read1(min(256*1024,length-len(body)))
                if not chunk:
                    raise ValueError('incomplete request body')
                body.extend(chunk)
            return bytes(body)

        def authorized(self):
            return secrets.compare_digest(self.headers.get('Authorization', ''), 'Bearer '+token)

        def do_PUT(self):
            if not self.authorized():
                return self.respond(401, {'error': 'unauthorized'})
            try:
                if self.headers.get('Transfer-Encoding'):
                    raise ValueError('Content-Length required')
                length = int(self.headers.get('Content-Length', '-1'))
                if not 0 < length <= MAX_WIRE:
                    return self.respond(413, {'error': 'bundle size limit'})
                wire = self.read_body(length)
                bundle = unpack(wire)
                if self.path != '/v1/observations/'+bundle.observation_id:
                    raise ValueError('path/observation mismatch')
                self.respond(200, memory.accept(wire))
            except BlockingIOError as ex:
                self.respond(503, {'error': str(ex)})
            except (ValueError, KeyError, TypeError) as ex:
                self.respond(409 if 'conflict' in str(ex) else 422, {'error': str(ex)})
            except (OSError, RuntimeError) as ex:
                self.respond(503, {'error': str(ex)})

        def do_GET(self):
            if not self.authorized():
                return self.respond(401, {'error': 'unauthorized'})
            if self.path == '/v1/objects':
                return self.respond(200, memory.objects())
            if self.path == '/v1/health':
                return self.respond(200,dict(ready=not memory.poisoned,map_id=memory.binding['map_id'],
                                            map_epoch=memory.binding['map_epoch'],query_model_enabled=memory.annotator.client is not None))
            self.respond(404, {'error': 'unknown route'})

        def do_POST(self):
            if not self.authorized():
                return self.respond(401, {'error': 'unauthorized'})
            if self.path != '/v1/queries':
                return self.respond(404, {'error': 'unknown route'})
            try:
                size=int(self.headers.get('Content-Length','-1'))
                if self.headers.get('Transfer-Encoding') or not 0<size<=8192:
                    return self.respond(413, {'error':'query size limit'})
                request=json.loads(self.read_body(size))
                return self.respond(200,memory.query(request))
            except (ValueError,KeyError,TypeError) as ex:
                self.respond(422,{'error':str(ex)})
            except (OSError,RuntimeError) as ex:
                self.respond(503,{'error':str(ex)})

    class BoundedServer(ThreadingHTTPServer):
        # Allow an observation to advance while one second-look request is waiting.
        # Two workers bound request memory; map publication still has one writer.
        daemon_threads=True

        def __init__(self,*args):
            self.workers=threading.BoundedSemaphore(2)
            self.tls_context=None
            super().__init__(*args)

        def process_request(self,request,address):
            if not self.workers.acquire(blocking=False):
                try:
                    if self.tls_context is None:
                        request.sendall(b'HTTP/1.0 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n')
                finally:
                    self.shutdown_request(request)
                return
            try:
                super().process_request(request,address)
            except Exception:
                self.workers.release()
                raise

        def process_request_thread(self,request,address):
            try:
                if self.tls_context:
                    request.settimeout(5.)
                    request=self.tls_context.wrap_socket(request,server_side=True)
                super().process_request_thread(request,address)
            except OSError:
                self.shutdown_request(request)
            finally:
                self.workers.release()

    server=BoundedServer((host, port), Handler)
    if tls_cert:
        import ssl
        context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version=ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(tls_cert,tls_key)
        server.tls_context=context
    return server
