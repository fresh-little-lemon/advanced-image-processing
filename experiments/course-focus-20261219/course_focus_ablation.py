"""Training-free focus evidence comparison. Known capture scales and noise only in oracle."""
import argparse,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import laplace, convolve1d, gaussian_filter, uniform_filter, minimum_filter, median_filter
from PIL import Image
from reliable_focus.core import guided_filter, encode_srgb,gray
from reliable_focus.crossfit_floor import estimate_crossfit
N=144
def fixture(scene):
    y,x=np.indices((N,N)); rng=np.random.default_rng(835+scene)
    mixed=gaussian_filter(rng.normal(size=(N,N)),.5)
    z=.43+.1*np.sin(x*(.14+.056*scene))+.075*np.sin(y*.61)+.05*np.sin((x+y)*.94)+.035*mixed
    z+=.085*((x-86)**2+(y-57)**2<25**2)
    rgb=np.clip(np.stack([z+.045*np.sin(y*.08),z,z-.055*np.cos(x*.08)],2),0,1)
    mask=x < 72+13*np.sin(y*.047+scene)
    blur=gaussian_filter(rgb,(2,2,0),mode='reflect')
    return rgb,mask,np.where(mask[...,None],rgb,blur),np.where(mask[...,None],blur,rgb)
def transform(y,method):
    if method=='laplace': return laplace(y,mode='reflect')**2/20
    hi=lambda z,ax: convolve1d(z,[1.,-1.],axis=ax,mode='reflect')/np.sqrt(2)
    lo=lambda z,ax: convolve1d(z,[1.,1.],axis=ax,mode='reflect')/np.sqrt(2)
    return (hi(lo(y,0),1)**2+lo(hi(y,0),1)**2+hi(hi(y,0),1)**2)/3
def image(out,name,a,gamma=True):
    a=encode_srgb(a) if gamma else a
    Image.fromarray(np.round(np.clip(a,0,1)*255).astype('uint8')).save(out/name)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,required=True); out=p.parse_args().output;out.mkdir(parents=True,exist_ok=False)
    rows=[]
    regimes=[('clean',1.,0,0),('A_noisy',1.,11,2),('B_noisy',1.,2,11),('equal_noise',1.,8,8),('darker_B',.65,8,8),('brighter_B',1.7,8,8)]
    methods=[('L0','laplace','raw',False),('L1','laplace','raw',True),('L2','laplace','estimated',True),('L3','laplace','oracle',True),('H1','haar','raw',True),('H2','haar','estimated',True),('H3','haar','oracle',True)]
    w2=np.square([.299,.587,.114]).sum()
    for scene in range(8):
      ref,mask,a0,b0=fixture(scene)
      edge=(mask!=minimum_filter(mask,size=11)) | ((~mask)!=minimum_filter(~mask,size=11))
      interior=~edge
      interior[:6]=False; interior[-6:]=False; interior[:,:6]=False; interior[:,-6:]=False
      for reg,e,sa,sb in regimes:
        for seed in (19,37,71):
          rng=np.random.default_rng(seed+scene*1000)
          ca=np.clip(a0+rng.normal(0,sa/255,a0.shape),0,1)
          cb=np.clip(e*b0+rng.normal(0,sb/255,b0.shape),0,1)
          a,b=ca,np.clip(cb/e,0,1); ya,yb=gray(a),gray(b)
          valid=(minimum_filter(np.all((ca>0)&(ca<1),axis=2),size=3)&minimum_filter(np.all((cb>0)&(cb<1),axis=2),size=3))
          support=uniform_filter(valid.astype(float),size=7)
          ablock=np.where(np.all((ca>0)&(ca<1),2)[...,None],a,0); bblock=np.where(np.all((cb>0)&(cb<1),2)[...,None],b,0)
          stats,_=estimate_crossfit(ablock,bblock)
          estimated=stats[0]**2-stats[1]**2
          true=( (sa/255)**2 - (sb/(255*e))**2 )*w2
          for mid,op,floor,smooth in methods:
            diff=transform(ya,op)-transform(yb,op)
            gap=uniform_filter(diff*valid,size=7)/np.maximum(support,1e-12)
            gap-=dict(raw=0,estimated=estimated,oracle=true)[floor]
            # Low valid support is separately declared; use the non-clipped source if available.
            wb=np.where(gap>0,1.,np.where(gap<0,0.,.5))
            va=np.all((ca>0)&(ca<1),2); vb=np.all((cb>0)&(cb<1),2)
            wb=np.where(support>=.7,wb,np.where(va&~vb,1.,np.where(vb&~va,0.,.5)))
            pred=guided_filter((ya+yb)/2,median_filter(wb,size=7)) if smooth else wb
            blend=pred[...,None]*a+(1-pred[...,None])*b
            mse=np.mean((blend-ref)**2); trusted=(support>=.7)&interior
            rows.append(dict(scene=scene,condition=reg,seed=seed,method=mid,
                decision_acc=np.mean(np.where(pred[trusted]==.5,.5,(pred[trusted]>.5)==mask[trusted])),
                valid_coverage=trusted.sum()/interior.sum(), edge_rmse=np.sqrt(np.mean((blend[edge]-ref[edge])**2)),
                psnr=-10*np.log10(mse),var_delta_est=estimated,var_delta_true=true))
            if scene==0 and reg=='B_noisy' and seed==19 and mid in ('L1','L2','L3','H2'):
                image(out,mid+'_weight.png',pred,False);image(out,mid+'_fused.png',blend)
          if scene==0 and reg=='B_noisy' and seed==19:
            for n,img in [('input_A',a),('input_B',b),('reference',ref),('focus_truth',mask)]: image(out,n+'.png',img,img.ndim==3)
    with (out/'scores.csv').open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    groups=defaultdict(list)
    for r in rows: groups[r['condition'],r['method']].append(r)
    agg={c:{m:{k:float(np.mean([r[k] for r in groups[c,m]])) for k in ['decision_acc','edge_rmse','psnr','valid_coverage','var_delta_est','var_delta_true']} for m,_,_,_ in methods} for c,*_ in regimes}
    (out/'summary.json').write_text(json.dumps(agg,indent=2))
    print(len(rows),'paired rows');print('\n'.join(c+' '+str([(m,round(d['psnr'],2),round(d['decision_acc']*100,1)) for m,d in v.items()]) for c,v in agg.items()))
if __name__=='__main__': main()
