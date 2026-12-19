"""Run a frozen two-source development probe, retaining raw detections and review panels."""
import argparse,json
from pathlib import Path
from data_integrity import sha256

def overlap(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return area/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)

def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    if a.out.exists():raise ValueError('Refusing overwrite')
    plan=json.loads(a.plan.read_text(encoding='utf8'));frozen=dict(plan['input_sha256']);frozen[str(a.plan.resolve())]=sha256(a.plan);frozen[str(Path(__file__).resolve())]=sha256(Path(__file__))
    for p,h in frozen.items():
        if sha256(Path(p))!=h:raise ValueError('Frozen input changed')
    if len(plan['rows'])!=2 or any(r['role']!='development_only' for r in plan['rows']):raise ValueError('Wrong development scope')
    a.out.mkdir(parents=True);(a.out/'labels').mkdir();(a.out/'review').mkdir()
    save(a.out/'launch.json',dict(input_sha256=frozen,configuration=plan['configuration'],model_predictions_expected=8))
    (a.out/'source_snapshot.py').write_bytes(Path(__file__).read_bytes());(a.out/'plan_snapshot.json').write_bytes(a.plan.read_bytes())
    from PIL import Image,ImageDraw
    for r in plan['rows']:
        with Image.open(r['image']) as im:
            if list(im.size)!=[r['width'],r['height']]:raise ValueError('Wrong dimensions')
        lines=[]
        for x1,y1,x2,y2 in r['boxes']:
            if not 0<=x1<x2<=r['width'] or not 0<=y1<y2<=r['height']:raise ValueError('Invalid manual box')
            lines.append(f"0 {(x1+x2)/2/r['width']:.9f} {(y1+y2)/2/r['height']:.9f} {(x2-x1)/r['width']:.9f} {(y2-y1)/r['height']:.9f}")
        (a.out/'labels'/Path(r['file']).with_suffix('.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf8')
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4);torch.set_num_interop_threads(2)
    results=[]
    for name,path in plan['models'].items():
        model=YOLO(path)
        for r in plan['rows']:
            pred=model.predict(source=r['image'],verbose=False,save=False,**plan['configuration'])[0]
            boxes=pred.boxes.xyxy.cpu().tolist();conf=pred.boxes.conf.cpu().tolist();cls=pred.boxes.cls.cpu().tolist()
            if any(int(c)!=0 for c in cls):raise ValueError('Unexpected class')
            scores=[[overlap(b,g) for g in r['boxes']] for b in boxes]
            results.append(dict(model=name,file=r['file'],boxes=boxes,confidence=conf,classes=cls,pairwise_iou=scores,max_manual_iou=max([x for row in scores for x in row],default=0),detections=len(boxes),manual_targets=len(r['boxes'])))
            canvas=Image.open(r['image']).convert('RGB');draw=ImageDraw.Draw(canvas)
            for g in r['boxes']:draw.rectangle(g,outline='#00ff66',width=4)
            for b,c in zip(boxes,conf):draw.rectangle(b,outline='#ff3366',width=4);draw.text((b[0],max(0,b[1]-15)),f'{c:.3f}',fill='white',stroke_width=1,stroke_fill='black')
            canvas.thumbnail((890,650));canvas.save(a.out/'review'/f"{name}_{Path(r['file']).stem}.jpg",quality=92)
        del model
    for r in plan['rows']:
        sheet=Image.new('RGB',(1800,1400),'#202020');draw=ImageDraw.Draw(sheet)
        for i,name in enumerate(plan['models']):
            tile=Image.open(a.out/'review'/f"{name}_{Path(r['file']).stem}.jpg");x=(i%2)*900;y=(i//2)*700
            sheet.paste(tile,(x,y+40));draw.text((x+10,y+10),name+' | green manual / red prediction',fill='white')
        sheet.save(a.out/'review'/f"sheet_{Path(r['file']).stem}.jpg",quality=92)
    for p,h in frozen.items():
        if sha256(Path(p))!=h:raise ValueError('Frozen input changed during inference')
    save(a.out/'inference_complete.json',dict(results=results,model_predictions=len(results),new_training=False,train_modified=False,independent_test=False,visually_reviewed=False,torch=torch.__version__,input_sha256=frozen))
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
