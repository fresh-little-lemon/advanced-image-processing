"""Reuse NLM work buffers without changing the float32 arithmetic."""
import argparse
import csv
import json
import time
from pathlib import Path
from benchmark import setup_run,np,read_scene,degrade,relative_gain,estimate_crossfit,sha
from scipy.ndimage import uniform_filter
import denoise_baseline as original

def denoise_buffered(rgb,sigma,radius=5):
    sigma=float(sigma)
    if sigma<0 or not np.isfinite(sigma):raise ValueError('sigma must be finite and nonnegative')
    if sigma==0:return rgb
    r,p=radius,original.PATCH_RADIUS
    src=np.asarray(rgb,dtype=np.float32)
    h,w=src.shape[:2]
    padded=np.pad(src,((r+p,r+p),(r+p,r+p),(0,0)),mode='reflect')
    def view(dy,dx):return padded[r+dy:r+dy+h+2*p,r+dx:r+dx+w+2*p]
    anchor=view(0,0)
    cand=np.zeros_like(src)
    weights=np.zeros((h,w),dtype=np.float32)
    largest=np.zeros_like(weights)
    work=np.empty_like(anchor)
    patch=np.empty(anchor.shape[:2],dtype=np.float32)
    filt=np.empty_like(patch)
    weight=np.empty_like(weights)
    rgb_work=np.empty_like(src)
    h2=(original.H_FACTOR*sigma)**2
    expected=2*sigma*sigma
    for dy in range(-r,r+1):
        for dx in range(-r,r+1):
            if (dy,dx)==(0,0):continue
            q=view(dy,dx)
            np.subtract(anchor,q,out=work)
            np.square(work,out=work)
            np.add(work[:,:,0],work[:,:,1],out=patch)
            np.add(patch,work[:,:,2],out=patch)
            np.divide(patch,3,out=patch)
            uniform_filter(patch,size=2*p+1,output=filt)
            np.subtract(filt[p:-p,p:-p],expected,out=weight)
            np.maximum(weight,0,out=weight)
            np.negative(weight,out=weight)
            np.divide(weight,h2,out=weight)
            np.exp(weight,out=weight)
            if dy>0:weight[-dy:,:]=0
            elif dy<0:weight[:-dy,:]=0
            if dx>0:weight[:,-dx:]=0
            elif dx<0:weight[:,:-dx]=0
            np.multiply(weight[:,:,None],q[p:-p,p:-p],out=rgb_work)
            np.add(cand,rgb_work,out=cand)
            np.add(weights,weight,out=weights)
            np.maximum(largest,weight,out=largest)
    np.multiply(largest[:,:,None],src,out=rgb_work)
    np.add(cand,rgb_work,out=cand)
    np.add(weights,largest,out=weights)
    out=np.divide(cand,weights[:,:,None],out=src.copy(),where=weights[:,:,None]>1e-14)
    return np.asarray(np.clip(out,0,1),dtype=np.float64)

def native(img,sigma,radius):
    prev=original.SEARCH_RADIUS;original.SEARCH_RADIUS=radius
    try:return original.denoise_nlm(img,float(sigma))
    finally:original.SEARCH_RADIUS=prev

def micro_correctness():
    rng=np.random.default_rng(902)
    checked=0
    for shape in ((5,7),(8,17),(32,49),(120,167)):
        for r in (3,5):
            for sigma in (0.,.01,.035,.075):
                img=rng.random((*shape,3))
                ref=native(img,sigma,r)
                test=denoise_buffered(img,sigma,r)
                assert np.array_equal(ref,test),(shape,r,sigma,float(np.max(abs(ref-test))))
                checked+=1
    return checked

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split',choices=('demo','dev'),default='demo')
    p.add_argument('--data',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--repeats',type=int,default=4)
    a=p.parse_args()
    small=micro_correctness()
    if a.repeats < 1:
        p.error('--repeats must be at least 1')
    try:
        _,inventory,data=setup_run(a.split,a.data,a.output)
    except (ValueError, FileExistsError) as error:
        p.error(str(error))
    scenes={scene['scene_id']:scene for scene in inventory}
    ids=('WHU-083','WHU-056','WHU-044') if a.split=='dev' else tuple(scenes)
    rows=[]
    for sid in ids:
        scene=scenes[sid];x=read_scene(scene,data)
        u,v=degrade(x['A'],x['B'],'bright_b_noise',20261219,int(sid[-3:]))
        g=relative_gain(u,v)
        sigma=estimate_crossfit(u,v)[0][1]/(g*float(np.linalg.norm([.299,.587,.114])))
        bn=np.clip(v/g,0,1)
        for radius in (3,5):
            ref=native(bn,sigma,radius)
            z=denoise_buffered(bn,sigma,radius)
            assert np.array_equal(ref,z),(sid,radius,np.max(np.abs(ref-z)))
            q=np.random.default_rng(899+radius)
            for rep in range(a.repeats):
                for method in q.permutation(['original','buffered']):
                    fn=native if method=='original' else denoise_buffered
                    t=time.perf_counter();pred=fn(bn,sigma,radius);duration=time.perf_counter()-t
                    assert np.array_equal(pred,ref)
                    rows.append(dict(scene=sid,radius=radius,method=method,rep=rep,seconds=duration))
            rr=[r for r in rows if r['scene']==sid and r['radius']==radius]
            ts={k:float(np.median([r['seconds'] for r in rr if r['method']==k])) for k in ('original','buffered')}
            print(sid,radius,ts,ts['original']/ts['buffered'],flush=True)
    f=a.output/'metrics.csv'
    with f.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    z={'status':'complete','standalone_array_checks':small,'scene_count':len(ids),'split':a.split,'rows':len(rows),
       'metrics_sha256':sha(f),'source_sha256':sha(Path(__file__)),
       'note':'Single CPU process, interleaved repeats, bitwise equality for specified Python-float sigma. Does not change the frozen benchmarks.'}
    (a.output/'protocol.json').write_text(json.dumps(z,indent=2)+'\n')
