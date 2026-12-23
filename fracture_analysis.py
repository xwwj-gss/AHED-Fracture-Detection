"""Fracture geometry from binary prediction masks (coordinates x=column, y=row).

Three MLX stages: ordered centerlines -> polyline length/dip -> normal widths.
No TensorFlow/MATLAB is needed. Original masks and MLX files are read-only.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.morphology import skeletonize

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
PALETTE = [(255,65,65),(40,230,100),(30,180,255),(255,195,30),(230,70,250),(30,235,235),(255,140,65)]


@dataclass
class Config:
    threshold: float = 150.0
    min_area: int = 50
    min_branch_length: float = 20.0
    tolerance: float = 1.0
    smooth_radius: int = 0
    width_spacing: float = 2.0
    tangent_window: float = 5.0
    ray_step: float = 0.5
    endpoint_margin: float = 2.0
    max_width: float | None = None
    foreground: str = 'light'

    def validate(self):
        if not 0 <= self.threshold <= 255 or self.min_area < 1:
            raise ValueError('threshold must be in [0,255] and min_area >= 1')
        if min(self.min_branch_length,self.tolerance,self.smooth_radius,self.endpoint_margin) < 0:
            raise ValueError('length/tolerance/radius/margin must be nonnegative')
        if min(self.width_spacing,self.tangent_window,self.ray_step) <= 0 or self.ray_step > 1:
            raise ValueError('spacing/window must be positive and ray_step in (0,1]')
        if self.max_width is not None and self.max_width <= 0:
            raise ValueError('max_width must be positive')
        return self


def read_mask(filename, config):
    with Image.open(filename) as source:
        gray = np.asarray(source.convert('L'))
    return gray > config.threshold if config.foreground == 'light' else gray < config.threshold


def clean_mask(mask, min_area):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask,dtype=np.uint8),connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels], labels, int(np.count_nonzero(keep))


def skeleton_graph(skeleton):
    """8-connected graph, suppressing redundant diagonal corner shortcuts.

    A diagonal is kept only if neither of the two shared cardinal pixels exists.
    This prevents spurious 3-cycles at an ordinary right-angle corner.
    """
    h,w = skeleton.shape
    nodes = set(int(v) for v in np.flatnonzero(skeleton))
    graph = {v:set() for v in nodes}
    for node in nodes:
        r,c = divmod(node,w)
        for dr,dc in ((-1,0),(0,-1),(-1,-1),(-1,1)):
            rr,cc = r+dr,c+dc
            if not (0 <= rr < h and 0 <= cc < w):
                continue
            other = rr*w+cc
            if other not in nodes:
                continue
            if dr and dc and (r*w+cc in nodes or rr*w+c in nodes):
                continue
            graph[node].add(other);graph[other].add(node)
    return graph


def edge_key(a,b):
    return (a,b) if a<b else (b,a)


def trace_graph(graph):
    """Every graph edge is visited exactly once, including closed cycles."""
    visited = set();paths=[]
    for start in sorted(graph):
        if not graph[start]:
            paths.append([start]);continue
        if len(graph[start]) == 2:
            continue
        for other in sorted(graph[start]):
            if edge_key(start,other) in visited:
                continue
            path=[start,other];visited.add(edge_key(start,other))
            while len(graph[path[-1]]) == 2:
                nxt = next(v for v in graph[path[-1]] if v != path[-2])
                key = edge_key(path[-1],nxt)
                if key in visited:
                    break
                visited.add(key);path.append(nxt)
            paths.append(path)
    # Components with no endpoints/junctions are loops, not empty results.
    for start in sorted(graph):
        for other in sorted(graph[start]):
            if edge_key(start,other) in visited:
                continue
            path=[start,other];visited.add(edge_key(start,other))
            while path[-1] != start:
                options=[v for v in sorted(graph[path[-1]]) if edge_key(path[-1],v) not in visited]
                if not options:
                    break
                nxt=options[0];visited.add(edge_key(path[-1],nxt));path.append(nxt)
            paths.append(path)
    return paths


def path_xy(path,width):
    nodes=np.asarray(path,dtype=np.int64)
    return np.column_stack((nodes%width,nodes//width)).astype(np.float64)


def cumulative_length(xy):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]


def prune_graph(graph,width,minimum):
    if minimum <= 0:
        return graph
    while True:
        remove=set()
        for path in trace_graph(graph):
            if len(path)==1:
                remove.add(path[0]);continue
            if path[0]==path[-1]:
                continue
            leaf=len(graph[path[0]])==1 or len(graph[path[-1]])==1
            if leaf and cumulative_length(path_xy(path,width))[-1] < minimum:
                remove.update(n for n in path if len(graph[n]) <= 2)
        if not remove:
            break
        for node in remove:
            for other in graph.pop(node):
                if other not in remove:
                    graph[other].discard(node)
    return graph


def trace_centerlines(mask,config):
    clean,labels,count=clean_mask(mask,config.min_area)
    # Padding makes border pixels safe; no fixed 324x432 assumption.
    skel=skeletonize(np.pad(clean,1))[1:-1,1:-1].copy()
    if config.smooth_radius:
        radius=config.smooth_radius
        footprint=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(radius*2+1,radius*2+1))
        # Keep smoothing inside the measured foreground; never bridge cracks
        # by inventing foreground outside the supplied segmentation mask.
        expanded=cv2.dilate(skel.astype('uint8'),footprint).astype(bool) & clean
        skel=skeletonize(np.pad(expanded,1))[1:-1,1:-1].copy()
    raw=skel.copy();graph=skeleton_graph(skel)
    prune_graph(graph,skel.shape[1],config.min_branch_length)
    skel[:]=False
    if graph:
        skel.flat[list(graph)]=True
    return clean,labels,count,raw,skel,graph,trace_graph(graph)


def rdp_indices(points,tolerance=1.):
    """Iterative Ramer-Douglas-Peucker using distance to the finite segment."""
    points=np.asarray(points,dtype=np.float64)
    if len(points)<=2:
        return np.arange(len(points),dtype=int)
    if len(points)>3 and np.array_equal(points[0],points[-1]):
        # Three distinct anchors keep a closed loop from collapsing to a
        # zero-length line, including when the user chooses a large Dmax.
        anchors=[0,(len(points)-1)//3,2*(len(points)-1)//3,len(points)-1]
        return np.unique(np.concatenate([rdp_indices(points[a:b+1],tolerance)+a for a,b in zip(anchors[:-1],anchors[1:])]))
    keep={0,len(points)-1};stack=[(0,len(points)-1)]
    while stack:
        i,j=stack.pop()
        if j-i<=1:
            continue
        vector=points[j]-points[i];den=float(vector@vector)
        inner=points[i+1:j]
        if den==0:
            distances=np.linalg.norm(inner-points[i],axis=1)
        else:
            t=np.clip((inner-points[i])@vector/den,0.,1.)
            distances=np.linalg.norm(inner-(points[i]+t[:,None]*vector),axis=1)
        k=int(np.argmax(distances))
        if distances[k]>tolerance:
            middle=i+1+k;keep.add(middle);stack.extend(((i,middle),(middle,j)))
    return np.array(sorted(keep),dtype=int)


def approximation_error(points,indices):
    maximum=0.
    for i,j in zip(indices[:-1],indices[1:]):
        section=points[i:j+1];vector=points[j]-points[i];den=float(vector@vector)
        if den:
            position=np.clip((section-points[i])@vector/den,0.,1.)
            distances=np.linalg.norm(section-(points[i]+position[:,None]*vector),axis=1)
        else:distances=np.linalg.norm(section-points[i],axis=1)
        maximum=max(maximum,float(distances.max(initial=0)))
    return maximum


def dip_angle(dx,dy):
    # Image y grows downwards; Cartesian y grows upwards. Undirected angle.
    return float(np.degrees(np.arctan2(-dy,dx))%180.)


def axial_mean(angles,lengths):
    if not len(angles) or sum(lengths)<=0:
        return None,0.
    a=np.deg2rad(np.asarray(angles)*2);weights=np.asarray(lengths)
    z=np.sum(weights*np.exp(1j*a))/weights.sum()
    if abs(z)<1e-6:
        return None,float(abs(z))
    return float(np.degrees(np.angle(z))/2%180),float(abs(z))


def bilinear(mask,xy):
    """Binary pixel-center interpolation, valid only inside the image."""
    xy=np.asarray(xy,dtype=np.float64);h,w=mask.shape
    x,y=xy[:,0],xy[:,1]
    valid=(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)
    x0=np.clip(np.floor(x).astype(int),0,w-1);y0=np.clip(np.floor(y).astype(int),0,h-1)
    x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    a=x-x0;b=y-y0
    value=((1-a)*(1-b)*mask[y0,x0]+a*(1-b)*mask[y0,x1]
           +(1-a)*b*mask[y1,x0]+a*b*mask[y1,x1])
    return value,valid


def ray_boundaries(mask,centers,directions,step=.5,max_distance=None):
    """First .5 foreground boundary on each ray; image exits are censored."""
    count=len(centers);distance=np.full(count,np.nan);status=np.full(count,'no_boundary',dtype=object)
    max_distance=max_distance or math.hypot(*mask.shape)
    for begin in range(0,count,1024):
        end=min(count,begin+1024);origin=centers[begin:end];normal=directions[begin:end]
        value,inside=bilinear(mask,origin)
        active=inside&(value>.5)
        status[begin:end][~active]='center_outside_mask'
        previous=value.copy();previous_t=0.;t=step
        while active.any() and t<=max_distance+step:
            indices=np.flatnonzero(active)
            sample=origin[indices]+t*normal[indices]
            values,inside=bilinear(mask,sample)
            border=indices[~inside]
            status[begin+border]='image_border';active[border]=False
            crossed=inside&(values<=.5)
            local=indices[crossed]
            if len(local):
                fraction=(previous[local]-.5)/np.maximum(previous[local]-values[crossed],1e-12)
                distance[begin+local]=previous_t+np.clip(fraction,0,1)*step
                status[begin+local]='ok';active[local]=False
            remaining=indices[inside&~crossed]
            previous[remaining]=values[inside&~crossed]
            previous_t=t;t+=step
    return distance,status


def interpolate_path(xy,cumulative,positions,closed):
    length=cumulative[-1]
    assert np.all(np.diff(cumulative)>0), 'Arc-length interpolation requires a strictly increasing grid'
    positions=np.mod(positions,length) if closed else np.clip(positions,0,length)
    return np.column_stack([np.interp(positions,cumulative,xy[:,axis]) for axis in (0,1)])


def measure_widths(mask,xy,config,branch_id=1,start_junction=False,end_junction=False):
    """Widths in native pixels along local centerline normals, on both sides."""
    cumulative=cumulative_length(xy);length=cumulative[-1]
    if len(xy)<2 or length==0:
        return []
    closed=np.array_equal(xy[0],xy[-1])
    target=np.arange(0,length,config.width_spacing)
    indices=np.unique(np.minimum(np.searchsorted(cumulative,target),len(xy)-2 if closed else len(xy)-1))
    if not closed:
        indices=np.unique(np.r_[indices,len(xy)-1])
    s=cumulative[indices];centers=xy[indices]
    left=interpolate_path(xy,cumulative,s-config.tangent_window,closed)
    right=interpolate_path(xy,cumulative,s+config.tangent_window,closed)
    tangent=right-left;norm=np.linalg.norm(tangent,axis=1)
    status=np.full(len(s),'ok',dtype=object)
    status[norm<1e-9]='undefined_tangent'
    tangent/=np.maximum(norm[:,None],1e-9)
    normals=np.column_stack((-tangent[:,1],tangent[:,0]))
    if not closed:
        status[(s<config.endpoint_margin)|(length-s<config.endpoint_margin)]='endpoint_margin'
        if start_junction: status[s<config.tangent_window]='junction_margin'
        if end_junction: status[length-s<config.tangent_window]='junction_margin'
    if closed and (start_junction or end_junction):
        status[np.minimum(s,length-s)<config.tangent_window]='junction_margin'
    # At an ordinary corner a centered window may straddle a bend; this is a
    # local normal width rather than a global horizontal/vertical bounding box.
    a,sa=ray_boundaries(mask,centers,normals,config.ray_step)
    b,sb=ray_boundaries(mask,centers,-normals,config.ray_step)
    status[(status=='ok')&(sa!='ok')]=sa[(status=='ok')&(sa!='ok')]
    status[(status=='ok')&(sb!='ok')]=sb[(status=='ok')&(sb!='ok')]
    if config.max_width is not None:
        status[(status=='ok')&(a+b>config.max_width)]='width_limit'
    records=[]
    for i in range(len(s)):
        valid=status[i]=='ok' and np.isfinite(a[i]+b[i])
        ap=centers[i]+a[i]*normals[i] if np.isfinite(a[i]) else [None,None]
        bp=centers[i]-b[i]*normals[i] if np.isfinite(b[i]) else [None,None]
        records.append(dict(branch_id=branch_id,sample_id=i+1,point_index=int(indices[i]),
                            x_px=float(centers[i,0]),y_px=float(centers[i,1]),arc_length_px=float(s[i]),
                            dip_angle_deg=dip_angle(*tangent[i]) if norm[i]>1e-9 else None,
                            width_px=float(a[i]+b[i]) if valid else None,valid=bool(valid),status=str(status[i]),
                            edge1_x_px=float(ap[0]) if ap[0] is not None else None,
                            edge1_y_px=float(ap[1]) if ap[1] is not None else None,
                            edge2_x_px=float(bp[0]) if bp[0] is not None else None,
                            edge2_y_px=float(bp[1]) if bp[1] is not None else None))
    return records


def width_statistics(samples):
    values=[r['width_px'] for r in samples if r['valid']]
    return dict(width_mean_px=float(np.mean(values)) if values else None,
                width_median_px=float(np.median(values)) if values else None,
                width_max_px=float(np.max(values)) if values else None,
                valid_width_samples=len(values),width_sample_count=len(samples),
                width_valid_fraction=len(values)/len(samples) if samples else 0.)


def analyze_mask(mask,config=None,stage='full'):
    config=(config or Config()).validate()
    clean,labels,components,raw,skel,graph,paths=trace_centerlines(mask,config)
    edge_count=sum(len(v) for v in graph.values())//2
    traced_edge_count=sum(max(0,len(p)-1) for p in paths)
    if traced_edge_count!=edge_count:
        raise RuntimeError("Centerline tracing did not cover every skeleton edge exactly once")
    branches=[];segments=[];samples=[]
    h,w=clean.shape
    for branch_id,path in enumerate(paths,1):
        xy=path_xy(path,w);closed=len(path)>1 and path[0]==path[-1]
        keep=rdp_indices(xy,config.tolerance) if stage!='trace' else np.arange(len(xy))
        poly=xy[keep];differences=np.diff(poly,axis=0);lengths=np.linalg.norm(differences,axis=1)
        angles=[dip_angle(*d) for d in differences]
        mean,coherence=axial_mean(angles,lengths)
        component=int(labels[int(xy[0,1]),int(xy[0,0])])
        start_j=len(graph[path[0]])>2;end_j=len(graph[path[-1]])>2
        profile=measure_widths(clean,xy,config,branch_id,start_j,end_j) if stage=='full' else []
        for row in profile:
            row['segment_id']=int(np.clip(np.searchsorted(keep,row['point_index'],side='right'),1,max(1,len(keep)-1)))
            row['component_id']=component
        flags=[]
        if closed: flags.append('closed_loop')
        if np.any((xy[:,0]==0)|(xy[:,0]==w-1)|(xy[:,1]==0)|(xy[:,1]==h-1)):flags.append('touches_image_border')
        if len(path)==1: flags.append('point_like')
        if start_j and end_j and cumulative_length(xy)[-1]<=3: flags.append('junction_connector')
        branch=dict(branch_id=branch_id,component_id=component,closed=bool(closed),
                    start_x_px=float(xy[0,0]),start_y_px=float(xy[0,1]),end_x_px=float(xy[-1,0]),end_y_px=float(xy[-1,1]),
                    length_px=float(lengths.sum()),skeleton_length_px=float(cumulative_length(xy)[-1]),
                    dip_angle_deg=mean,dip_acute_deg=min(mean,180-mean) if mean is not None else None,
                    angle_coherence=coherence,point_count=len(xy),vertex_count=len(poly),key_node_count=len(poly)-int(closed),
                    max_approx_error_px=approximation_error(xy,keep),segment_count=len(lengths),
                    flags=';'.join(flags),**width_statistics(profile))
        branches.append(dict(stats=branch,xy=xy,polyline=poly,vertex_indices=keep,samples=profile))
        for segment_id,(a,b,length,angle) in enumerate(zip(poly[:-1],poly[1:],lengths,angles),1):
            subset=[s for s in profile if s['segment_id']==segment_id]
            segments.append(dict(branch_id=branch_id,component_id=component,segment_id=segment_id,
                                 x1_px=float(a[0]),y1_px=float(a[1]),x2_px=float(b[0]),y2_px=float(b[1]),
                                 length_px=float(length),dip_angle_deg=angle,dip_acute_deg=min(angle,180-angle),
                                 **width_statistics(subset)))
        samples.extend(profile)
    angles=[row['dip_angle_deg'] for row in segments];lengths=[row['length_px'] for row in segments]
    dominant,coherence=axial_mean(angles,lengths)
    summary=dict(image_width_px=w,image_height_px=h,units='px',branch_count=len(branches),
                 component_count=components,skeleton_components=int(cv2.connectedComponents(skel.astype('uint8'),connectivity=8)[0]-1),
                 endpoints=sum(len(v)==1 for v in graph.values()),junction_pixels=sum(len(v)>2 for v in graph.values()),
                 skeleton_pixels=int(skel.sum()),skeleton_edges=edge_count,traced_edges=traced_edge_count,pruned_skeleton_pixels=int(raw.sum()-skel.sum()),
                 segment_count=len(segments),key_node_count=len({tuple(v) for b in branches for v in b['polyline']}),
                 branch_key_node_count_sum=sum(b['stats']['key_node_count'] for b in branches),
                 max_approx_error_px=max((b['stats']['max_approx_error_px'] for b in branches),default=0.),dmax_px=config.tolerance,
                 closed_loop_count=sum(b['stats']['closed'] for b in branches),
                 total_length_px=float(sum(b['stats']['length_px'] for b in branches)),
                 total_skeleton_length_px=float(sum(b['stats']['skeleton_length_px'] for b in branches)),
                 dominant_dip_angle_deg=dominant,angle_coherence=coherence,
                 raw_foreground_fraction=float(np.mean(mask)),clean_foreground_fraction=float(np.mean(clean)),
                 **width_statistics(samples))
    warning=[]
    if not branches: warning.append('no_centerline_after_filtering')
    if segments and summary['angle_coherence']<.2: warning.append('multiple_orientations_no_single_dip')
    if np.mean(mask)>.8: warning.append('mask_nearly_full')
    if stage=='full' and branches and not summary['valid_width_samples']:warning.append('no_valid_width_samples')
    summary['warnings']=';'.join(warning)
    if summary['max_approx_error_px']>config.tolerance+1e-8:
        raise RuntimeError('Polyline exceeds requested Dmax')
    component_rows=[]
    for component in sorted({b['stats']['component_id'] for b in branches}):
        bs=[b['stats'] for b in branches if b['stats']['component_id']==component]
        ss=[s for s in segments if s['component_id']==component]
        angle,coherence=axial_mean([s['dip_angle_deg'] for s in ss],[s['length_px'] for s in ss])
        component_rows.append(dict(component_id=component,branch_count=len(bs),
             length_px=float(sum(b['length_px'] for b in bs)),skeleton_length_px=float(sum(b['skeleton_length_px'] for b in bs)),
             dip_angle_deg=angle,dip_acute_deg=min(angle,180-angle) if angle is not None else None,angle_coherence=coherence,
             **width_statistics([s for s in samples if s['component_id']==component])))
    return dict(clean=clean,raw_skeleton=raw,skeleton=skel,branches=branches,segments=segments,samples=samples,components=component_rows,summary=summary)


def write_csv(path,rows,columns=None):
    columns=columns or (list(rows[0]) if rows else [])
    with Path(path).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def finite_json(value):
    if isinstance(value,(float,np.floating)) and not math.isfinite(value):return None
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value


def write_json(path,data):
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(finite_json(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temporary.replace(path)


def save_binary(path,array):
    Image.fromarray((array.astype('uint8')*255)).save(path,compress_level=3)


def render_maps(result,output,image_path=None):
    h,w=result['clean'].shape
    line_width=max(1,round(min(h,w)/450))
    canvas=Image.new('RGB',(w,h),(0,0,0));draw=ImageDraw.Draw(canvas)
    if image_path:
        with Image.open(image_path) as im:
            if im.size!=(w,h):
                raise ValueError('Original image and prediction dimensions differ; no implicit resize is allowed.')
            background=im.convert('RGB')
    else:background=Image.fromarray(np.uint8(result['clean'])*100).convert('RGB')
    overlay=background.copy();overdraw=ImageDraw.Draw(overlay)
    svg=ET.Element('svg',xmlns='http://www.w3.org/2000/svg',width=str(w),height=str(h),viewBox='0 0 %d %d'%(w,h))
    ET.SubElement(svg,'rect',width='100%',height='100%',fill='black')
    for branch in result['branches']:
        row=branch['stats'];points=[tuple(p) for p in branch['polyline']]
        color=PALETTE[(row['branch_id']-1)%len(PALETTE)]
        if len(points)>1:
            draw.line(points,fill=color,width=line_width);overdraw.line(points,fill=color,width=line_width)
            element=ET.SubElement(svg,'polyline',points=' '.join('%.3f,%.3f'%p for p in points),fill='none',stroke='rgb(%d,%d,%d)'%color,**{'stroke-width':str(line_width),'data-branch-id':str(row['branch_id'])})
            ET.SubElement(element,'title').text='Branch %d; length %.3f px; dip %s deg'%(row['branch_id'],row['length_px'],row['dip_angle_deg'])
        else:
            x,y=points[0];draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
        for node_id,(x,y) in enumerate(points[:-1] if row['closed'] else points):
            radius=max(1,line_width)
            draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=(255,255,255))
            overdraw.ellipse((x-radius,y-radius,x+radius,y+radius),fill=(255,255,255))
            ET.SubElement(svg,'circle',cx='%.3f'%x,cy='%.3f'%y,r=str(radius),fill='white',**{'data-branch-id':str(row['branch_id']),'data-node-id':str(node_id)})
    canvas.save(output/'fracture_polyline_map_color.png',compress_level=3)
    overlay.save(output/'fracture_overlay.png',compress_level=3)
    ET.ElementTree(svg).write(output/'fracture_polyline_map_color.svg',encoding='utf-8',xml_declaration=True)
    width_overlay=overlay.copy();wd=ImageDraw.Draw(width_overlay)
    valid=[r for r in result['samples'] if r['valid']]
    # Limit visual cross sections, retaining all numerical samples in CSV.
    for row in valid[::max(1,math.ceil(len(valid)/150))]:
        wd.line([(row['edge1_x_px'],row['edge1_y_px']),(row['edge2_x_px'],row['edge2_y_px'])],fill=(255,255,40),width=max(1,line_width//2))
    if result['samples']:width_overlay.save(output/'fracture_width_map.png',compress_level=3)
    # Small preview suitable for inspecting high-resolution batch results.
    tiles=[]
    for im in (background,canvas,width_overlay):
        tile=im.copy();tile.thumbnail((480,480));tiles.append(tile)
    height=max(t.height for t in tiles);preview=Image.new('RGB',(sum(t.width for t in tiles),height),(20,20,20))
    x=0
    for tile in tiles:preview.paste(tile,(x,0));x+=tile.width
    preview.save(output/'preview.png')


def draw_reference_panel(ax,polylines,node_count,full_extent=None):
    """Reference style: black segments, hollow key nodes, frame, NODE COUNT."""
    ax.set_facecolor('white');ax.set_xticks([]);ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(True);spine.set_linewidth(.55)
    if polylines:
        for xy in polylines:
            ax.plot(xy[:,0],xy[:,1],color='black',linewidth=.55,zorder=2)
        vertices=np.unique(np.concatenate(polylines),axis=0)
        ax.scatter(vertices[:,0],vertices[:,1],s=5.,facecolors='white',edgecolors='black',linewidths=.4,zorder=3)
    else:vertices=np.zeros((1,2))
    # Use the physical axes ratio, so each branch retains its actual inclination.
    box=ax.get_position();fig=ax.figure
    aspect=box.width*fig.get_figwidth()/(box.height*fig.get_figheight())
    if full_extent is not None:
        # Pixel centres are 0..w-1 / 0..h-1; the frame is their outer boundary.
        # No padding, automatic crop or footer outside the original image extent.
        image_w,image_h=full_extent
        ax.set_xlim(-.5,image_w-.5);ax.set_ylim(image_h-.5,-.5)
        # Put strokes on the outermost pixel centres so right/bottom are not clipped.
        for side,position in (('left',0),('right',image_w-1),('top',0),('bottom',image_h-1)):
            spine=ax.spines[side];spine.set_position(('data',position))
            spine.set_linewidth(.72);spine.set_antialiased(False);spine.set_snap(False)
    else:
        lo=vertices.min(axis=0);hi=vertices.max(axis=0)
        span=np.maximum(hi-lo,1.)
        height=max(float(span[1]/.76),float(span[0]/(.85*aspect)),4.)
        width=height*aspect;cx=(lo[0]+hi[0])/2
        top=lo[1]-.055*height
        ax.set_xlim(cx-width/2,cx+width/2);ax.set_ylim(top+height,top)
    ax.set_aspect('equal',adjustable='box')
    ax.text(.95,.035,str(node_count),transform=ax.transAxes,ha='right',va='bottom',fontsize=10,color='black')


def render_reference_figures(result,output):
    """All three original MLX stages and reference plotting share this one file."""
    import matplotlib
    matplotlib.use('Agg',force=True)
    import matplotlib.pyplot as plt
    from matplotlib import rc_context
    h,w=result['clean'].shape
    settings={'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
              'font.size':10,'svg.fonttype':'none','pdf.fonttype':42,'axes.linewidth':.55,
              'figure.facecolor':'white','savefig.facecolor':'white'}
    def single_panel(figsize,bounds):
        fig=plt.figure(figsize=figsize)
        return fig,fig.add_axes(bounds)
    def export(fig,prefix,raster_dpi=600):
        fig.canvas.draw()
        # A single-panel figure has no inter-panel alignment comparison.
        rect=fig.axes[0].get_position()
        if len(fig.axes)==1:
            write_json(prefix.with_suffix('.alignment.json'),dict(verdict='NOT APPLICABLE',reason='single-panel',
                       axes_bbox_fraction=list(rect.bounds)))
        for extension in ('.png','.svg','.pdf'):
            fig.savefig(prefix.with_suffix(extension),dpi=raster_dpi,facecolor='white')
        plt.close(fig)
    with rc_context(settings):
        # The network PNG is exactly w x h pixels, with the frame on the image edge.
        fig,ax=single_panel((w/100.,h/100.),[0.,0.,1.,1.])
        draw_reference_panel(ax,[b['polyline'] for b in result['branches']],result['summary']['key_node_count'],(w,h))
        export(fig,output/'fracture_polyline_map',raster_dpi=100)
        branch_dir=output/'polyline_branches';branch_dir.mkdir(exist_ok=True)
        manifest=[]
        for branch in result['branches']:
            row=branch['stats'];count=row['key_node_count']
            prefix=branch_dir/('branch_%03d_nodes_%03d'%(row['branch_id'],count))
            fig,ax=single_panel((2.,1.5),[.06,.07,.90,.88])
            draw_reference_panel(ax,[branch['polyline']],count)
            export(fig,prefix)
            manifest.append(dict(branch_id=row['branch_id'],key_node_count=count,annotation=str(count),
                                 png=prefix.name+'.png',svg=prefix.name+'.svg',pdf=prefix.name+'.pdf'))
        write_json(output/'polyline_maps_manifest.json',dict(annotation_meaning='Number of unique key nodes, NOT fracture ID',
                   whole_network_key_nodes=result['summary']['key_node_count'],branch_maps=manifest))


def export_result(result,output,config,source,image_path=None,stage='full'):
    output.mkdir(parents=True,exist_ok=True)
    if image_path:
        with Image.open(image_path) as original:
            if original.size!=(result['clean'].shape[1],result['clean'].shape[0]):
                result['summary']['warnings']=';'.join(filter(None,[result['summary']['warnings'],'overlay_original_size_mismatch']))
                image_path=None
    save_binary(output/'cleaned_mask.png',result['clean'])
    save_binary(output/'skeleton.png',result['skeleton'])
    # Ordered points retain branch order; sorting by row would destroy curves.
    def point_rows():
        for branch in result['branches']:
            b=branch['stats']
            for i,(x,y) in enumerate(branch['xy']):
                yield dict(branch_id=b['branch_id'],component_id=b['component_id'],point_index=i,x_px=x,y_px=y,closed=b['closed'])
    write_csv(output/'centerline_points.csv',point_rows(),['branch_id','component_id','point_index','x_px','y_px','closed'])
    def node_rows():
        for branch in result['branches']:
            b=branch['stats']
            for i,(point_index,(x,y)) in enumerate(zip(branch['vertex_indices'],branch['polyline'])):
                yield dict(branch_id=b['branch_id'],component_id=b['component_id'],node_id=i+1,point_index=int(point_index),x_px=float(x),y_px=float(y),closure_duplicate=bool(b['closed'] and i==len(branch['polyline'])-1))
    write_csv(output/'key_nodes.csv',node_rows(),['branch_id','component_id','node_id','point_index','x_px','y_px','closure_duplicate'])
    write_csv(output/'fracture_metrics.csv',[b['stats'] for b in result['branches']],list(result['branches'][0]['stats']) if result['branches'] else ['branch_id','length_px','dip_angle_deg','width_mean_px','width_max_px'])
    write_csv(output/'components.csv',result['components'],list(result['components'][0]) if result['components'] else ['component_id','length_px','dip_angle_deg','width_mean_px'])
    if stage!='trace':
        write_csv(output/'segments.csv',result['segments'],list(result['segments'][0]) if result['segments'] else ['branch_id','segment_id','length_px','dip_angle_deg'])
        render_maps(result,output,image_path)
        render_reference_figures(result,output)
    if stage=='full':
        write_csv(output/'width_samples.csv',result['samples'],list(result['samples'][0]) if result['samples'] else ['branch_id','sample_id','x_px','y_px','width_px','valid','status'])
    payload=dict(source=str(source),stage=stage,parameters=asdict(config),coordinate_convention='zero-based x=column, y=row; y downward; unoriented Cartesian trace angle [0,180) deg',
                 dip_meaning='2D image-plane trace inclination; no 3D geological dip is inferred',
                 length_definition='sum of polyline segment lengths; digital skeleton length also reported',
                 width_definition='sum of distances to FIRST foreground/background boundary on each local normal ray; image-border intersections are censored',
                 summary=result['summary'],branches=[dict(metrics=b['stats'],vertices_xy=b['polyline'].tolist()) for b in result['branches']])
    write_json(output/'fractures.json',payload)


def matching_image(source,image_dir):
    if image_dir is None:return None
    for ext in (source.suffix,'.jpg','.png','.jpeg','.tif','.bmp'):
        filename=Path(image_dir)/(source.stem+ext)
        if filename.is_file():return filename
    return None



def resolve_mask(directory,stem):
    candidates=[p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stem==stem]
    if len(candidates)!=1:
        raise ValueError('Expected exactly one mask for %s in %s; found %d'%(stem,directory,len(candidates)))
    return candidates[0]


def paired_metric_fields(summary):
    angle=summary['dominant_dip_angle_deg']
    count=summary['branch_count']
    return dict(fracture_dip_angle_deg=angle,dip_angle_coherence=summary['angle_coherence'],
                dip_angle_reliable=bool(angle is not None and summary['angle_coherence']>=.2),
                fracture_length_px=summary['total_length_px'],
                mean_branch_length_px=summary['total_length_px']/count if count else None,
                fracture_width_px=summary['width_mean_px'],width_median_px=summary['width_median_px'],
                width_max_px=summary['width_max_px'],branch_count=count,key_node_count=summary['key_node_count'],
                valid_width_samples=summary['valid_width_samples'],max_approx_error_px=summary['max_approx_error_px'],
                warnings=summary['warnings'])


def compare_mask_pairs(prediction_source,gt_dir,output,config,names=None,limit=None,alignment='strict'):
    """One summary row per image: GT and prediction measured in the GT pixel grid."""
    gt_dir=Path(gt_dir).resolve();prediction_source=Path(prediction_source).resolve();output=Path(output).resolve()
    if not gt_dir.is_dir():raise ValueError('GT directory does not exist: '+str(gt_dir))
    if output in (gt_dir,prediction_source):raise ValueError('Output must differ from both inputs')
    files=[prediction_source] if prediction_source.is_file() else sorted(p for p in prediction_source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if names:
        selected=[]
        for name in names:
            stem=Path(name).stem
            matches=[p for p in files if p.stem==stem]
            if len(matches)!=1:raise ValueError('Expected exactly one prediction for '+stem)
            selected.append(matches[0])
        files=selected
    if limit is not None:
        if limit<1:raise ValueError('--limit must be positive')
        files=files[:limit]
    if not files:raise ValueError('No supported prediction images found')
    if len({p.stem for p in files})!=len(files):raise ValueError('Duplicate prediction basenames')
    # Validate the complete pairing before creating outputs.
    pairs=[(resolve_mask(gt_dir,p.stem),p) for p in files]
    output.mkdir(parents=True,exist_ok=True)
    state=dict(mode='gt_prediction_comparison',started_at=datetime.now().astimezone().isoformat(),
               gt_dir=str(gt_dir),prediction_input=str(prediction_source),parameters=asdict(config),
               alignment_policy=alignment,measurement_grid='GT native pixels',units='px',total=len(pairs),completed=0,failed=0,runs=[])
    write_json(output/'batch_status.json',state);rows=[]
    for index,(gt_path,pred_path) in enumerate(pairs,1):
        stem=pred_path.stem;start=time.perf_counter()
        print('[%d/%d] GT + prediction: %s'%(index,len(pairs),stem),flush=True)
        row=dict(image=stem,status='failed',units='px',dmax_px=config.tolerance,gt_file=str(gt_path),pred_file=str(pred_path))
        try:
            gt=read_mask(gt_path,config);pred=read_mask(pred_path,config)
            gt_h,gt_w=gt.shape;pred_h,pred_w=pred.shape
            resized=pred.shape!=gt.shape
            if resized:
                if alignment=='strict':raise ValueError('GT/prediction sizes differ: %s vs %s; use --align-prediction resize to measure in GT pixels'%(gt.shape,pred.shape))
                pred=cv2.resize(pred.astype('uint8'),(gt_w,gt_h),interpolation=cv2.INTER_NEAREST).astype(bool)
                print('  prediction resized %dx%d -> GT %dx%d (nearest-neighbor binary mask)'%(pred_w,pred_h,gt_w,gt_h),flush=True)
            row.update(gt_width_px=gt_w,gt_height_px=gt_h,pred_source_width_px=pred_w,pred_source_height_px=pred_h,
                       measurement_width_px=gt_w,measurement_height_px=gt_h,pred_resized_to_gt=resized,
                       pred_scale_x=gt_w/pred_w,pred_scale_y=gt_h/pred_h,
                       alignment_method='nearest_neighbor_binary' if resized else 'identity')
            for role,mask,source in (('gt',gt,gt_path),('pred',pred,pred_path)):
                result=analyze_mask(mask,config,'full');folder=output/role/stem
                export_result(result,folder,config,source,stage='full')
                row.update({role+'_'+key:value for key,value in paired_metric_fields(result['summary']).items()})
                row[role+'_output_dir']=str(folder)
                write_json(folder/'comparison_alignment.json',dict(role=role,source_file=str(source),
                           source_size_px=[pred_w,pred_h] if role=='pred' else [gt_w,gt_h],measurement_size_px=[gt_w,gt_h],
                           resized=bool(resized and role=='pred'),method=row['alignment_method'] if role=='pred' else 'identity',
                           threshold_before_resize=config.threshold,units='GT native px'))
            row['length_difference_px']=row['pred_fracture_length_px']-row['gt_fracture_length_px']
            row['width_difference_px']=(row['pred_fracture_width_px']-row['gt_fracture_width_px']
                                        if row['pred_fracture_width_px'] is not None and row['gt_fracture_width_px'] is not None else None)
            a,b=row['gt_fracture_dip_angle_deg'],row['pred_fracture_dip_angle_deg']
            delta=abs(a-b)%180 if a is not None and b is not None else None
            row['dip_angle_difference_deg']=min(delta,180-delta) if delta is not None else None
            row['dip_angle_difference_reliable']=row['gt_dip_angle_reliable'] and row['pred_dip_angle_reliable']
            row['status']='success';state['completed']+=1
            print('  GT length=%.3f; pred length=%.3f px'%(row['gt_fracture_length_px'],row['pred_fracture_length_px']),flush=True)
        except Exception as exc:
            row['error']=repr(exc);state['failed']+=1;print('  FAILED '+repr(exc),flush=True)
        row['seconds']=round(time.perf_counter()-start,3);rows.append(row);state['runs'].append(row)
        # Union of columns retains failure messages even if other pairs succeed.
        available=list(dict.fromkeys(key for item in rows for key in item))
        preferred=['image','status','gt_fracture_dip_angle_deg','pred_fracture_dip_angle_deg',
                   'gt_fracture_length_px','pred_fracture_length_px','gt_fracture_width_px','pred_fracture_width_px',
                   'dip_angle_difference_deg','length_difference_px','width_difference_px',
                   'gt_dip_angle_reliable','pred_dip_angle_reliable','dip_angle_difference_reliable','units','dmax_px']
        columns=[key for key in preferred if key in available]+[key for key in available if key not in preferred]
        write_csv(output/'summary.csv',rows,columns);write_json(output/'batch_status.json',state)
    state['finished_at']=datetime.now().astimezone().isoformat();write_json(output/'batch_status.json',state)
    write_json(output/'summary_definitions.json',dict(row='one matched image pair',gt_prefix='manually labelled mask',pred_prefix='detected mask',
               length='sum of simplified polyline segment lengths after identical area/spur filtering',
               width='mean of valid double-sided local-normal width samples',
               dip='length-weighted axial mean of segment angles, [0,180) degrees; image y axis inverted; 2D trace only',
               dip_reliability='coherence >= 0.2; low coherence means multiple orientations, inspect segments.csv',
               coordinates='all paired measurements and maps in GT native pixel grid',
               resize='threshold first, nearest-neighbor binary resize only if explicitly requested; sources unchanged',
               differences='prediction minus GT for length/width; smallest axial angular difference for dip'))
    print('FINISHED: %d/%d matched pairs successful; %d failed; %s'%(state['completed'],len(pairs),state['failed'],output),flush=True)
    return 1 if state['failed'] else 0


def _axial_error_degrees(reference, prediction):
    delta = abs(float(reference) - float(prediction)) % 180.0
    return min(delta, 180.0 - delta)


def _excel_error_ratio(reference, prediction, angle=False):
    if reference is None or prediction is None or float(reference) == 0:
        return None
    difference = _axial_error_degrees(reference, prediction) if angle else abs(float(prediction) - float(reference))
    return difference / abs(float(reference))


def _branch_match_groups(reference_branches, prediction_branches, tolerance_px=5.0, min_score=0.25):
    """Assign predicted skeleton branches to the closest marked branch by centerline overlap."""
    groups = {i: [] for i in range(len(reference_branches))}
    if not reference_branches or not prediction_branches:
        return groups
    shape = (max(int(max(b['xy'][:, 1].max() for b in reference_branches + prediction_branches)) + 2, 2),
             max(int(max(b['xy'][:, 0].max() for b in reference_branches + prediction_branches)) + 2, 2))
    ref_maps = []
    for branch in reference_branches:
        skeleton = np.zeros(shape, dtype=np.uint8)
        pts = np.asarray(branch['xy'], dtype=np.int32)
        skeleton[pts[:, 1], pts[:, 0]] = 1
        ref_maps.append((skeleton, cv2.distanceTransform(1 - skeleton, cv2.DIST_L2, 3)))
    for predicted in prediction_branches:
        pts = np.asarray(predicted['xy'], dtype=np.int32)
        pred_skeleton = np.zeros(shape, dtype=np.uint8)
        pred_skeleton[pts[:, 1], pts[:, 0]] = 1
        pred_distance = cv2.distanceTransform(1 - pred_skeleton, cv2.DIST_L2, 3)
        best_index, best_score = None, 0.0
        for i, (ref_skeleton, ref_distance) in enumerate(ref_maps):
            precision = float(np.mean(ref_distance[pts[:, 1], pts[:, 0]] <= tolerance_px))
            ref_points = np.argwhere(ref_skeleton > 0)
            recall = float(np.mean(pred_distance[ref_points[:, 0], ref_points[:, 1]] <= tolerance_px)) if len(ref_points) else 0.0
            score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            if score > best_score:
                best_index, best_score = i, score
        if best_index is not None and best_score >= min_score:
            groups[best_index].append(predicted)
    return groups


def _branch_measurement(branches, metric):
    if not branches:
        return 0.0, 0
    if metric == 'length':
        return float(sum(b['stats']['length_px'] for b in branches)), 0
    if metric == 'angle':
        angle, _ = axial_mean([b['stats']['dip_angle_deg'] for b in branches if b['stats']['dip_angle_deg'] is not None],
                              [b['stats']['length_px'] for b in branches if b['stats']['dip_angle_deg'] is not None])
        return float(angle) if angle is not None else 0.0, 0
    valid_widths = [row['width_px'] for branch in branches for row in branch['samples']
                    if row['valid'] and row['width_px'] is not None]
    widths_below3 = [width for width in valid_widths if width < 3.0]
    if metric == 'width_lt3_ratio':
        return (len(widths_below3) / len(valid_widths) if valid_widths else 0.0), len(widths_below3)
    if metric == 'width_lt3':
        return (float(np.mean(widths_below3)) if widths_below3 else 0.0), len(widths_below3)
    return (float(np.mean(valid_widths)) if valid_widths else 0.0), len(widths_below3)


def export_model_comparison_excel(input_dir, output_file, config):
    """Measure each marked branch, map model branches by centerline proximity, and write the three-sheet template."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter

    input_dir = Path(input_dir).resolve()
    output_file = Path(output_file).resolve()
    files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    labels = {}
    model_files = {}
    for path in files:
        if path.stem.lower().startswith('01-'):
            labels[path.stem[3:]] = path
        elif '-' in path.stem:
            model, key = path.stem.split('-', 1)
            if model.lower() != '01':
                model_files.setdefault(model.lower(), {})[key] = path
    if not labels:
        raise ValueError('No labelled masks named 01-*.png/jpg/... were found in ' + str(input_dir))
    if not model_files:
        raise ValueError('No model masks named MODEL-*.png/jpg/... were found in ' + str(input_dir))
    display_names = {'ahed': 'AHED', 'hed': 'HED', 'fcn': 'FCN', 'unet': 'U-net',
                     'dcncrack': 'DCNCrack', 'deepcrack': 'DeepCrack', 'ca': 'CA-HED', 'sa': 'SA-HED'}
    template_order = ['ahed', 'hed', 'fcn', 'unet', 'dcncrack', 'deepcrack', 'ca', 'sa']
    model_keys = [name for name in template_order if name in model_files]
    model_keys.extend(sorted((name for name in model_files if name not in model_keys), key=str.casefold))
    model_names = [display_names.get(name, name) for name in model_keys]
    records = []
    for key, label_path in sorted(labels.items(), key=lambda item: item[0].casefold()):
        print('[Excel] measuring ' + label_path.name, flush=True)
        label_result = analyze_mask(read_mask(label_path, config), config, stage='full')
        model_results = {}
        for model_key in model_keys:
            path = model_files.get(model_key, {}).get(key)
            model_results[model_key] = analyze_mask(read_mask(path, config), config, stage='full') if path else None
        mapped = {}
        for model_key, result in model_results.items():
            mapped[model_key] = _branch_match_groups(label_result['branches'], result['branches']) if result else {i: [] for i in range(len(label_result['branches']))}
        sample_id = key.split('_', 1)[0].zfill(3)
        for index, label_branch in enumerate(label_result['branches']):
            label_width, label_width_count = _branch_measurement([label_branch], 'width')
            label_stats = label_branch['stats']
            label_values = {'length': float(label_stats['length_px']),
                            'angle': float(label_stats['dip_angle_deg']) if label_stats['dip_angle_deg'] is not None else 0.0,
                            'width': label_width, 'width_lt3': _branch_measurement([label_branch], 'width_lt3')[0],
                            'width_lt3_ratio': _branch_measurement([label_branch], 'width_lt3_ratio')[0], 'width_count': label_width_count}
            model_values = {}
            for model_key in model_keys:
                matches = mapped[model_key].get(index, [])
                width_value, width_count = _branch_measurement(matches, 'width')
                model_values[model_key] = {
                    'length': _branch_measurement(matches, 'length')[0],
                    'angle': _branch_measurement(matches, 'angle')[0],
                    'width': width_value,
                    'width_lt3': _branch_measurement(matches, 'width_lt3')[0],
                    'width_lt3_ratio': _branch_measurement(matches, 'width_lt3_ratio')[0],
                    'width_count': width_count,
                }
            records.append({'sample': sample_id if index == 0 else '', 'sample_key': key,
                            'branch_id': index + 1, 'label': label_values, 'models': model_values})

    workbook = Workbook()
    workbook.remove(workbook.active)
    specifications = [('长度', 'length', False), ('倾角', 'angle', True), ('宽度', 'width', False)]
    for sheet_name, metric, is_angle in specifications:
        ws = workbook.create_sheet(sheet_name)
        header_fill = PatternFill('solid', fgColor='D9E1F2')
        bottom = Side(style='thin', color='B7C9D6')

        if metric == 'width':
            # 宽度表：标记宽度、AHED 宽度、差值(标记-AHED)、差值<3px
            headers = ['样本', '标记宽度(px)', 'AHED宽度(px)',
                       '差值(标记-AHED)(px)', '差值<3px']
            ws.append(headers)

            signed_pairs = []   # (label - ahed)
            abs_pairs = []      # |label - ahed|

            for row in records:
                label_w = row['label']['width']
                ahed_w = row['models'].get('ahed', {}).get('width')
                sample = row['sample'] or row['sample_key']
                if ahed_w is None:
                    ws.append([sample, label_w, None, None, None])
                    continue
                diff_signed = label_w - ahed_w
                diff_abs = abs(diff_signed)
                signed_pairs.append(diff_signed)
                abs_pairs.append(diff_abs)
                ws.append([sample, label_w, ahed_w, diff_signed,
                           '是' if diff_abs < 3.0 else '否'])

            n = len(signed_pairs)
            lt3_signed = sum(1 for d in signed_pairs if d < 3.0)
            lt3_abs = sum(1 for d in abs_pairs if d < 3.0)
            ratio_signed = lt3_signed / n if n else 0.0
            ratio_abs = lt3_abs / n if n else 0.0

            base = len(records) + 3
            ws.cell(base, 1, '标记宽度 - AHED宽度 < 3px 占比').font = Font(bold=True)
            ws.cell(base, 2, ratio_signed).number_format = '0.00%'
            ws.cell(base, 3, f'{lt3_signed}/{n} 分支')
            ws.cell(base + 1, 1, '|标记宽度 - AHED宽度| < 3px 占比').font = Font(bold=True)
            ws.cell(base + 1, 2, ratio_abs).number_format = '0.00%'
            ws.cell(base + 1, 3, f'{lt3_abs}/{n} 分支')

            for cell in ws[1]:
                cell.font = Font(bold=True, color='1F1F1F', size=10)
                cell.fill = header_fill
                cell.alignment = Alignment(horizontal='center', vertical='center')
                cell.border = Border(bottom=bottom)
            ws.freeze_panes = 'B2'
            ws.sheet_view.showGridLines = True
            for row_idx in range(2, len(records) + 2):
                ws.cell(row_idx, 1).alignment = Alignment(horizontal='center')
                for col in (2, 3, 4):
                    ws.cell(row_idx, col).number_format = '0.0000'
                ws.cell(row_idx, 5).alignment = Alignment(horizontal='center')
                ws.row_dimensions[row_idx].height = 18
            for col, width in {1: 12, 2: 14, 3: 15, 4: 18, 5: 10}.items():
                ws.column_dimensions[get_column_letter(col)].width = width
            ws.auto_filter.ref = f'A1:E{len(records) + 1}'
            continue

        # ===== 长度 / 倾角：保持原样 =====
        headers = [''] + ['标记'] + model_names + [''] + ['小于5%', '小于10%']
        ws.append(headers)
        for row in records:
            values = [row['sample'], row['label'][metric]]
            values.extend(row['models'][name_key][metric] for name_key in model_keys)
            values.extend(['', '', ''])
            ws.append(values)

        summary_col = len(model_names) + 3
        for offset, (model_key, model_name) in enumerate(zip(model_keys, model_names), 2):
            ws.cell(offset, summary_col, model_name)
            errors = [_excel_error_ratio(row['label'][metric], row['models'][model_key][metric], is_angle)
                      for row in records]
            valid = [value for value in errors if value is not None]
            ws.cell(offset, summary_col + 1, sum(value < 0.05 for value in valid) / len(valid) if valid else 0.0)
            ws.cell(offset, summary_col + 2, sum(value < 0.10 for value in valid) / len(valid) if valid else 0.0)

        ws.freeze_panes = 'B2'
        ws.sheet_view.showGridLines = True
        for cell in ws[1]:
            cell.font = Font(bold=True, color='1F1F1F', size=10)
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = Border(bottom=bottom)
        for row_idx in range(2, len(records) + 2):
            ws.cell(row_idx, 1).alignment = Alignment(horizontal='center')
            for col in range(2, len(model_names) + 3):
                ws.cell(row_idx, col).number_format = '0.0000'
            ws.row_dimensions[row_idx].height = 18
        for row_idx in range(2, len(model_names) + 2):
            ws.cell(row_idx, summary_col + 1).number_format = '0.00%'
            ws.cell(row_idx, summary_col + 2).number_format = '0.00%'
            for col in range(summary_col, summary_col + 3):
                ws.cell(row_idx, col).alignment = Alignment(horizontal='center')
        widths = {1: 10, 2: 13}
        for col in range(3, len(model_names) + 3):
            widths[col] = 14
        widths[summary_col] = 15
        widths[summary_col + 1] = 12
        widths[summary_col + 2] = 12
        for col, width in widths.items():
            ws.column_dimensions[get_column_letter(col)].width = width
        for col in (len(model_names) + 2,):
            ws.column_dimensions[get_column_letter(col)].width = 3
        ws.auto_filter.ref = f'A1:{get_column_letter(len(model_names) + 2)}{len(records) + 1}'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_file)
    print(f'Excel saved: {output_file} ({len(records)} marked branches, {len(model_names)} models)', flush=True)
    return output_file


def main(argv=None,default_stage='full'):
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path(__file__).parent,help='One mask or a directory of masks (default: script folder)')
    p.add_argument('--output',type=Path,help='Separate output directory; masks are never overwritten')
    p.add_argument('--gt-dir',type=Path,help='Compare matched GT masks and predictions in summary.csv')
    p.add_argument('--excel-comparison',dest='excel_comparison',action='store_true',default=True,help='Export marked masks and model masks to a three-sheet comparison workbook (default)')
    p.add_argument('--standard-analysis',dest='excel_comparison',action='store_false',help='Run the original per-image CSV/map analysis instead of the comparison workbook')
    p.add_argument('--excel-output',type=Path,default=Path(__file__).parent/'lianghua_result.xlsx',help='Excel output path for --excel-comparison')
    p.add_argument('--align-prediction',choices=['strict','resize'],default='strict',help='Pair mode: strict size check or explicit nearest-neighbor mapping to GT dimensions')
    p.add_argument('--image-dir',type=Path,help='Optional original RGB images, matched by basename')
    p.add_argument('--stage',choices=['trace','polyline','full'],default=default_stage)
    p.add_argument('--threshold',type=float,default=150.)
    p.add_argument('--min-area',type=int,default=50)
    p.add_argument('--min-branch-length',type=float,default=20.)
    p.add_argument('--tolerance',type=float,default=1.,help='Dmax in native pixels (default: 1)')
    p.add_argument('--smooth-radius',type=int,default=0)
    p.add_argument('--width-spacing',type=float,default=2.)
    p.add_argument('--tangent-window',type=float,default=5.)
    p.add_argument('--ray-step',type=float,default=.5)
    p.add_argument('--endpoint-margin',type=float,default=2.)
    p.add_argument('--max-width',type=float)
    p.add_argument('--foreground',choices=['light','dark'],default='light')
    p.add_argument('--names',nargs='+',help='Process only these exact filenames or basenames')
    p.add_argument('--limit',type=int,help='Process only first N files for a quick check')
    args=p.parse_args(argv)
    config=Config(args.threshold,args.min_area,args.min_branch_length,args.tolerance,args.smooth_radius,args.width_spacing,args.tangent_window,args.ray_step,args.endpoint_margin,args.max_width,args.foreground).validate()
    source=args.input.resolve()
    if not source.exists():p.error('Input does not exist: '+str(source))
    files=[source] if source.is_file() else sorted(f for f in source.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
    if args.names:
        names=set(args.names)
        files=[f for f in files if f.name in names or f.stem in names]
    if args.limit is not None:
        if args.limit<1:p.error('--limit must be positive')
        files=files[:args.limit]
    if not files:p.error('No supported images found')
    stems=[f.stem for f in files]
    if len(set(stems))!=len(stems):p.error('Input contains duplicate basenames; use separate output directories')
    output=(args.output or Path(__file__).parent/('results_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if output==source or (source.is_dir() and output==source):p.error('Output must differ from input')
    if args.excel_comparison:
        try:
            export_model_comparison_excel(source,args.excel_output,config)
            return 0
        except ValueError as exc:p.error(str(exc))
    if args.gt_dir:
        if args.stage!='full':p.error('GT comparison requires --stage full')
        try:return compare_mask_pairs(source,args.gt_dir,output,config,args.names,args.limit,args.align_prediction)
        except ValueError as exc:p.error(str(exc))
    output.mkdir(parents=True,exist_ok=True)
    state=dict(started_at=datetime.now().astimezone().isoformat(),input=str(source),output=str(output),stage=args.stage,parameters=asdict(config),units='px',total=len(files),completed=0,failed=0,runs=[])
    write_json(output/'batch_status.json',state)
    summaries=[]
    for index,filename in enumerate(files,1):
        start=time.perf_counter();folder=output/filename.stem
        print('[%d/%d] %s'%(index,len(files),filename.name),flush=True)
        try:
            mask=read_mask(filename,config)
            result=analyze_mask(mask,config,args.stage)
            export_result(result,folder,config,filename,matching_image(filename,args.image_dir),args.stage)
            row=dict(image=filename.name,status='success',**result['summary'],seconds=round(time.perf_counter()-start,3),output_dir=str(folder))
            summaries.append(row);state['completed']+=1
            print('  branches=%d length=%.2f px mean_width=%s px (%.2fs)'%(row['branch_count'],row['total_length_px'],row['width_mean_px'],row['seconds']),flush=True)
        except Exception as exc:
            row=dict(image=filename.name,status='failed',error=repr(exc),seconds=round(time.perf_counter()-start,3));state['failed']+=1
            print('  FAILED '+repr(exc),flush=True)
        state['runs'].append(row)
        write_json(output/'batch_status.json',state)
        if summaries:write_csv(output/'summary.csv',summaries)
    state['finished_at']=datetime.now().astimezone().isoformat();write_json(output/'batch_status.json',state)
    print('FINISHED: %d/%d successful; %d failed; %s'%(state['completed'],len(files),state['failed'],output),flush=True)
    return 1 if state['failed'] else 0


if __name__=='__main__':raise SystemExit(main())