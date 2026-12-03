import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

def products(labels, raster, resolution, origin, yaw=0., statuses=None):
    """Convert a label grid into world-frame regions (map pixel to world with resolution, origin and yaw)."""
    h,w=labels.shape; c,s=math.cos(yaw),math.sin(yaw)
    def world(x,y):
        a,b=(float(x)+.5)*resolution,(h-float(y)-.5)*resolution
        return [origin[0]+c*a-s*b,origin[1]+s*a+c*b]
    rgb=np.repeat(raster[...,None],3,axis=2).copy(); regions=[]
    for value in np.unique(labels):
        i=int(value)
        if not i:continue
        mask=labels==i; rows,cols=np.where(mask)
        color=np.random.default_rng(i+46).integers(55,235,3)
        rgb[mask]=(rgb[mask]*.35+color*.65).astype(np.uint8)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        polygons=[[world(x,y) for x,y in cv2.approxPolyDP(contour,2.,True)[:,0]] for contour in contours]
        regions.append(dict(id=i,status=(statuses or {}).get(i,'provisional'),area_m2=len(rows)*resolution**2,
            centroid_map_xy=world(cols.mean(),rows.mean()),polygons_map_xy=polygons,semantic_type=None))
    edges=set()
    for a,b in [(labels[1:],labels[:-1]),(labels[:,1:],labels[:,:-1])]:
        valid=(a>0)&(b>0)&(a!=b)
        for x,y in np.unique(np.sort(np.column_stack([a[valid],b[valid]]),axis=1),axis=0):
            edges.add((int(x),int(y)))
    for region in regions:
        region['adjacent_proposal_ids']=sorted({b if a==region['id'] else a for a,b in edges if region['id'] in (a,b)})
    image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
    for region in regions:
        rows,cols=np.where(labels==region['id']);x,y=int(np.median(cols)),int(np.median(rows))
        draw.text((x,y),str(region['id']),fill='black',stroke_width=1,stroke_fill='white')
    report=dict(schema_version=1,frame_id='map',regions=regions,room_count_verified=False,
        label_image=dict(encoding='32SC1',row_zero='top',resolution=resolution,origin_map_xy=list(origin),origin_yaw=yaw),
        caveat='Geometric proposals; adjacency is not a verified doorway. Open-plan functional zones belong in a separate semantic layer.')
    return report,np.asarray(image)

def save(output,hits,labels,rgb,report,metadata):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'evidence.npz',hits=hits,**metadata)
    np.save(output/'labels.npy',labels)
    Image.fromarray(rgb).save(output/'preview.png')
    (output/'regions.json').write_text(json.dumps(report,indent=2))
