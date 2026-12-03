"""Causal ROS 2 input node. No motion publishers, Qwen calls or sensor recording."""
from collections import deque
from dataclasses import fields
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy,qos_profile_sensor_data
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import PointCloud2,Image
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from std_srvs.srv import Trigger
from diagnostic_msgs.msg import DiagnosticArray,DiagnosticStatus,KeyValue
from tf2_ros import Buffer,TransformListener,TransformException
from .geometry import Settings,Evidence,Tracker,segment
from rob7_sysnav_bridge.core import decode_cloud,transform_matrix,transform_points
from .products import products,save

class RoomSegmentation(Node):
    """Live node: accumulates LiDAR evidence on the map and publishes room regions and labels."""
    def __init__(self):
        super().__init__('room_segmentation')
        defaults=dict(map_topic='/map',lidar_topic='/lidar_points',target_frame='map',
            scan_period_s=1.,point_stride=4,max_voxels=250000,voxel_xy_m=.05,voxel_z_m=.1,
            update_period_s=2.,max_height_cells=30000000,max_input_points=2000000,
            max_message_age_s=2.,tf_wait_s=1.,max_map_cells=500000,confirm_updates=3,
            id_match_iou=.3,output_dir='~/.ros/room_segmentation')
        defaults.update(vars(Settings()))
        self.p={k:self.declare_parameter(k,v).value for k,v in defaults.items()}
        for k in ('scan_period_s','update_period_s','max_message_age_s','tf_wait_s','voxel_xy_m','voxel_z_m'):
            if not math.isfinite(self.p[k]) or self.p[k]<=0:raise ValueError(k+' must be positive and finite')
        for k in ('point_stride','max_voxels','max_height_cells','max_input_points','max_map_cells','confirm_updates'):
            if type(self.p[k]) is not int or self.p[k]<1:raise ValueError(k+' must be a positive integer')
        if not 0<self.p['id_match_iou']<=1:raise ValueError('id_match_iou must be in (0,1]')
        if not self.p['target_frame'] or self.p['target_frame'].startswith('/'):raise ValueError('invalid target_frame')
        self.settings=Settings(**{f.name:self.p[f.name] for f in fields(Settings)})
        self.settings.validate(self.p['voxel_z_m'])
        self.new_state();self.map=None;self.last_clock=None;self.clock_fault=False
        self.tf=Buffer(cache_time=Duration(seconds=max(10.,self.p['max_message_age_s']+self.p['tf_wait_s'])))
        self.listener=TransformListener(self.tf,self)
        latched=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid,self.p['map_topic'],self.on_map,latched)
        self.create_subscription(PointCloud2,self.p['lidar_topic'],self.on_cloud,qos_profile_sensor_data)
        self.labels_pub=self.create_publisher(Image,'~/labels',latched)
        self.preview_pub=self.create_publisher(Image,'~/preview',latched)
        self.regions_pub=self.create_publisher(String,'~/regions',latched)
        self.walls_pub=self.create_publisher(OccupancyGrid,'~/walls',latched)
        self.diag_pub=self.create_publisher(DiagnosticArray,'~/diagnostics',10)
        self.create_service(Trigger,'~/reset',self.reset)
        self.create_service(Trigger,'~/save',self.save_result)
        self.create_timer(.05,self.process)
        self.create_timer(self.p['update_period_s'],self.update)
        self.create_timer(1.,self.diagnostics)
        self.add_on_set_parameters_callback(lambda _:SetParametersResult(successful=False,reason='restart node to change settings'))

    def new_state(self):
        dz=self.p['voxel_z_m']; low=self.settings.floor_z+self.settings.wall_min_above_floor
        high=self.settings.floor_z+self.settings.wall_max_above_floor
        self.evidence=Evidence(self.p['voxel_xy_m'],dz,self.p['max_voxels'],
            math.floor((low+1e-9)/dz)*dz,math.ceil((high-1e-9)/dz)*dz)
        self.tracker=Tracker(self.p['id_match_iou'],self.p['confirm_updates'])
        self.pending=deque(maxlen=3);self.last_scan=-1;self.updated_scans=0;self.latest=None
        self.counters=dict(integrated_scans=0,processed_points=0,rejected=0);self.last_error=''

    def reset(self,request,response):
        self.new_state();self.clock_fault=False;self.last_clock=None
        response.success=True;response.message='Evidence and proposal IDs reset; start a new downstream graph epoch.'
        return response

    def now(self):
        now=self.get_clock().now().nanoseconds
        if self.last_clock is not None and now<self.last_clock:self.clock_fault=True
        self.last_clock=now
        return now

    def on_map(self,msg):
        """Store the occupancy map after checking its frame and orientation."""
        try:
            if msg.header.frame_id!=self.p['target_frame']:raise ValueError('map frame differs from target_frame')
            q=msg.info.origin.orientation
            transform_matrix([0,0,0],[q.x,q.y,q.z,q.w])
            if abs(q.x)+abs(q.y)>1e-6:raise ValueError('tilted occupancy maps unsupported')
            if not 0<msg.info.width*msg.info.height<=self.p['max_map_cells'] or len(msg.data)!=msg.info.width*msg.info.height:
                raise ValueError('invalid or oversized map')
            if not math.isfinite(msg.info.resolution) or msg.info.resolution<=0:raise ValueError('invalid map resolution')
            if not all(math.isfinite(v) for v in [msg.info.origin.position.x,msg.info.origin.position.y]):raise ValueError('invalid map origin')
            signature=(msg.info.width,msg.info.height,msg.info.resolution,msg.info.origin.position.x,msg.info.origin.position.y,q.z,q.w)
            if self.map is not None and signature!=self.signature:
                self.last_error='Map grid changed: match room masks in map coordinates when cells align.'
            self.map=msg;self.signature=signature
        except ValueError as exc:self.reject(exc)

    def reject(self,error):
        self.counters['rejected']+=1;self.last_error=str(error)

    def on_cloud(self,msg):
        """Queue a scan if its stamp is valid, not future and not stale."""
        now=self.now();stamp=Time.from_msg(msg.header.stamp).nanoseconds
        if self.clock_fault:return
        if now<=0 or stamp<=0 or stamp>now+100000000 or now-stamp>self.p['max_message_age_s']*1e9:
            self.reject('invalid, future or stale acquisition stamp');return
        if stamp-self.last_scan<self.p['scan_period_s']*1e9:return
        self.last_scan=stamp
        if len(self.pending)==self.pending.maxlen:self.reject('TF queue full; oldest scan dropped')
        self.pending.append((msg,time.monotonic()))

    def process(self):
        now=self.now()
        if self.clock_fault:return
        while self.pending:
            msg,queued=self.pending[0];stamp=Time.from_msg(msg.header.stamp)
            try:
                if now-stamp.nanoseconds>self.p['max_message_age_s']*1e9:raise ValueError('queued scan stale')
                t=self.tf.lookup_transform(self.p['target_frame'],msg.header.frame_id,stamp).transform
                matrix=transform_matrix([t.translation.x,t.translation.y,t.translation.z],
                    [t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w])
                points,_=decode_cloud(bytes(msg.data),[dict(name=f.name,offset=f.offset,datatype=f.datatype,count=f.count) for f in msg.fields],
                    msg.width,msg.height,msg.point_step,msg.row_step,msg.is_bigendian,max_points=self.p['max_input_points'])
                stride=self.p['point_stride'];phase=self.evidence.scans%stride
                points=transform_points(points[phase::stride],matrix)
                self.evidence.integrate(points);self.counters['integrated_scans']+=1;self.counters['processed_points']+=len(points)
            except TransformException as exc:
                if time.monotonic()-queued<self.p['tf_wait_s']:return
                self.reject(exc)
            except (ValueError,TypeError,OverflowError) as exc:self.reject(exc)
            self.pending.popleft()

    def update(self):
        """Re-run segmentation when new scans arrived since the last update and publish the result."""
        if self.clock_fault or self.map is None or self.evidence.scans==self.updated_scans:return
        try:
            m=self.map;h,w=m.info.height,m.info.width;res=m.info.resolution
            q=m.info.origin.orientation;yaw=math.atan2(2*q.w*q.z,1-2*q.z*q.z)
            origin=[m.info.origin.position.x,m.info.origin.position.y]
            cells=np.asarray(m.data).reshape(h,w)[::-1]
            hits=self.evidence.raster((h,w),res,origin,yaw,self.p['max_height_cells'])
            labels,walls=segment(hits,cells>=0,cells>=65,res,self.evidence.zmin,self.evidence.dz,self.settings)
            labels,statuses=self.tracker.update(labels,resolution=res,origin=origin,yaw=yaw)
            raster=np.full(cells.shape,205,np.uint8);raster[cells==0]=254;raster[cells>=65]=0
            report,rgb=products(labels,raster,res,origin,yaw,statuses)
            publication_stamp=self.get_clock().now().to_msg()
            publication_ns=publication_stamp.sec*1_000_000_000+publication_stamp.nanosec
            report['label_image']['shape']=[h,w]
            report.update(frame_id=self.p['target_frame'],stamp_ns=publication_ns,settings=vars(self.settings),
                scan_count=self.evidence.scans,evicted_voxels=self.evidence.evictions,
                id_policy='overlap proposals; geometry changes invalidate mask matching; splits/merges not yet debounced')
            for pub,array,encoding in [(self.labels_pub,labels.astype('<i4'),'32SC1'),(self.preview_pub,rgb,'rgb8')]:
                image=Image();image.header.frame_id=self.p['target_frame'];image.header.stamp=publication_stamp
                image.height,image.width=h,w;image.encoding=encoding;image.step=w*(4 if encoding=='32SC1' else 3);image.data=array.tobytes();pub.publish(image)
            self.regions_pub.publish(String(data=json.dumps(report)))
            wallmap=OccupancyGrid();wallmap.header.frame_id=self.p['target_frame'];wallmap.header.stamp=self.get_clock().now().to_msg();wallmap.info=m.info
            wallmap.data=np.where(cells[::-1]<0,-1,np.where(walls[::-1],100,0)).astype(np.int8).ravel().tolist();self.walls_pub.publish(wallmap)
            self.latest=(hits,labels,rgb,report,dict(resolution=res,origin=origin,zmin=self.evidence.zmin,dz=self.evidence.dz))
            self.updated_scans=self.evidence.scans
        except (ValueError,RuntimeError) as exc:self.reject(exc)

    def save_result(self,request,response):
        try:
            if self.latest is None:raise ValueError('no completed proposal yet')
            output=Path(self.p['output_dir']).expanduser()/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            save(output,*self.latest);response.success=True;response.message=str(output)
        except (ValueError,OSError) as exc:response.success=False;response.message=str(exc)
        return response

    def diagnostics(self):
        self.now();status=DiagnosticStatus(name='room_segmentation',hardware_id='geometry_only',
            level=DiagnosticStatus.ERROR if self.clock_fault else DiagnosticStatus.WARN,
            message='Clock reversed: call ~/reset and reset downstream graph epoch' if self.clock_fault else 'Provisional geometry; room correctness and online stability unverified')
        values=dict(self.counters,active_voxels=len(self.evidence.cells),evictions=self.evidence.evictions,
            queued_scans=len(self.pending),last_error=self.last_error)
        status.values=[KeyValue(key=k,value=str(v)) for k,v in values.items()]
        msg=DiagnosticArray();msg.header.stamp=self.get_clock().now().to_msg();msg.status=[status];self.diag_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args);node=None
    try:node=RoomSegmentation();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node is not None:node.destroy_node()
        rclpy.try_shutdown()
