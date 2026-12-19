"""Generate the unpublished qualitative comparison panels from frozen runs."""
import argparse
import csv
import json
from pathlib import Path
from benchmark import ROOT, np, read_scene, degrade, predictions, sha, encode_srgb
from scipy.ndimage import laplace, gaussian_filter, uniform_filter
from PIL import Image, ImageDraw

def roi(a,b):
    ya,yb=a@np.array([.299,.587,.114]),b@np.array([.299,.587,.114])
    s=np.abs(np.abs(laplace(gaussian_filter(ya,1.3)))-np.abs(laplace(gaussian_filter(yb,1.3))))
    h,w=s.shape
    side=max(6,min(h,w)//6)
    response=uniform_filter(s,2*side+1)
    y,x=np.unravel_index(np.argmax(response[side:-side,side:-side]),(h-2*side,w-2*side))
    return int(x),int(y),int(x+2*side),int(y+2*side)

def panel(i,box):
    full=Image.fromarray(np.uint8(encode_srgb(i)*255+.5))
    crop=full.crop(box).resize((145,145),Image.Resampling.BICUBIC)
    ImageDraw.Draw(full).rectangle(box,outline='#FFC000',width=max(2,full.width//200))
    full.thumbnail((300,178),Image.Resampling.LANCZOS)
    out=Image.new('RGB',(300,331),'white')
    out.paste(full,((300-full.width)//2,(180-full.height)//2))
    out.paste(crop,((300-crop.width)//2,184))
    return out

def main(args):
    state=json.loads((args.test/'protocol.json').read_text())
    csv_file=args.test/'metrics.csv'
    assert state['status']=='complete' and state['scenes']==94
    assert sha(csv_file)==state['metrics_sha256']
    freeze=json.loads(args.freeze.read_text())
    m=freeze['selected']; b='gff_gain_r'
    c='bright_b_noise'
    values={}
    for r in csv.DictReader(csv_file.open()):
        if r['condition']==c and r['method'] in [m,b]:
            values.setdefault(r['scene'],{})[r['method']]=float(r['psnr'])
    ranked=sorted((v[m]-v[b],k) for k,v in values.items())
    manifest={s['scene_id']:s for s in json.loads((ROOT/'data/manifests'/state['manifest']).read_text())}
    pid=lambda sid:int(sid.rsplit('-',1)[1])
    args.output.mkdir(parents=True,exist_ok=False)
    info={}
    for name,(difference,sid) in [('median',ranked[len(ranked)//2]),('failure',ranked[0])]:
        imgs=read_scene(manifest[sid],args.data)
        a,bb=degrade(imgs['A'],imgs['B'],c,state['seed'],pid(sid))
        rect=roi(a,bb)
        showcase={'source-a':a,'source-b':bb,'ref':imgs['GT'],**dict(predictions(a,bb,[b,m]))}
        for k,image in showcase.items():
            panel(image,rect).save(args.output/f'{name}-{k}.jpg',quality=94)
        info[name]=dict(scene=sid,condition=c,roi=rect,psnr_delta=difference,psnr=values[sid])
    # Fixed first real scene ID, no ranking; both outputs shown with no reference.
    scene=json.loads((ROOT/'data/manifests/external_test_v1.json').read_text())[0]
    x=read_scene(scene,args.data)
    a,bb=x['A'],x['B']
    rect=roi(a,bb)
    for k,image in {'source-a':a,'source-b':bb,**dict(predictions(a,bb,['gff_linear',m]))}.items():
        panel(image,rect).save(args.output/f'real-{k}.jpg',quality=94)
    info['external']=dict(scene=scene['scene_id'],condition='clean',roi=rect,reference=None)
    (args.output/'readme.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test',required=True,type=Path)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    main(p.parse_args())
