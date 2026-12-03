"""Portable cached-evidence CLI; does not require ROS imports or a running robot."""
import argparse
from dataclasses import fields
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from .geometry import Settings,segment
from .products import products,save

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True,help='height-evidence.npz or saved evidence.npz')
    parser.add_argument('--map',type=Path,required=True,help='ROS map YAML matching evidence raster')
    parser.add_argument('--output',type=Path,required=True,help='new directory; never overwritten')
    parser.add_argument('--params',type=Path,help='same ROS parameter YAML used by the live node')
    args=parser.parse_args();params={}
    if args.params:
        params=yaml.safe_load(args.params.read_text())['room_segmentation']['ros__parameters']
    settings=Settings(**{f.name:params[f.name] for f in fields(Settings) if f.name in params})
    data=np.load(args.evidence);cfg=yaml.safe_load(args.map.read_text())
    resolution=float(cfg['resolution']);origin=cfg['origin'];yaw=float(origin[2])
    if abs(float(data['resolution'])-resolution)>1e-6 or not np.allclose(data['origin'],origin[:2],atol=1e-5):
        raise ValueError('evidence and map resolution/origin differ')
    raster=np.asarray(Image.open(args.map.parent/cfg['image']).convert('L'))
    occupied=raster < 255*(1-float(cfg.get('occupied_thresh',.65)))
    # This CLI accepts the standard trinary maps exported by this project.
    if int(cfg.get('negate',0))!=0:raise ValueError('negate maps are unsupported')
    labels,_=segment(data['hits'],raster!=205,occupied,resolution,float(data['zmin']),float(data['dz']),settings)
    report,rgb=products(labels,raster,resolution,origin[:2],yaw)
    report['settings']=vars(settings)
    save(args.output,data['hits'],labels,rgb,report,dict(resolution=resolution,origin=origin[:2],zmin=float(data['zmin']),dz=float(data['dz'])))
    print(f'{len(report["regions"])} provisional regions saved to {args.output}')

if __name__=='__main__':main()
