"""Warm start from M6. Score on val_dev at the deployed shape, not on test footage."""
import shutil

import cv2
import numpy as np
from smoke_v2_paths import RUN, PREV, DATA, read, save, sha
from eval_board_parity_20261219 import (
    load_yolo_gt_boxes, decode_fire_boxes, evaluate_at_threshold, compute_ap50,
)

META = dict(orig_w=640, orig_h=384, scale_x=1., scale_y=1., pad_x=0., pad_y=0.)


def devset():
    items, images = [], []
    for p in sorted((DATA/"images/val_dev").glob("*.png")):
        label = DATA/"labels/val_dev"/(p.stem+".txt")
        assert label.exists()
        items.append(dict(id=p.stem, source="hard" if p.stem.startswith("hard_") else "base",
                          gt_xyxy=load_yolo_gt_boxes(label,640,384)))
        images.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
    return items, np.stack(images).transpose(0,3,1,2).copy()


def score(items, preds):
    metrics = evaluate_at_threshold(items,preds,.25)
    hard = metrics["by_source"]["hard"]
    assert hard["images"] >= 20 and hard["gt"] == 0
    fp = hard["empty_fp_images"]
    ap = compute_ap50(items,preds)
    # Precommitted preference for zero metal/steam errors without sacrificing recall.
    fitness = (.45*ap + .30*metrics["f1"] + .25*metrics["recall"]
               - .50*fp/hard["images"] - .015*bool(fp))
    return dict(fitness=fitness, ap50=ap, f1=metrics["f1"], recall=metrics["recall"],
                hard_fp=fp, hard_n=hard["images"], all_fp=metrics["empty_fp_images"])


def train():
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import strip_optimizer

    RUN.mkdir(parents=True)
    initial = PREV/"smoke_yolo11n.pt"
    assert sha(initial)=="c52dd90b53681ba565875ebdecc60ce37a128397fe8611237847c74e0aa87926"
    items, images = devset()
    history = []
    for stage, epochs, batch, lr in [(1,12,16,.003),(2,10,24,.0012)]:
        winner = RUN/f"chosen_stage{stage}.pt"
        best = -float("inf")

        @torch.inference_mode()
        def rank(trainer):
            nonlocal best
            net = trainer.ema.ema
            net.eval()
            preds = {}
            for j in range(0,len(items),16):
                t = torch.from_numpy(images[j:j+16]).to(trainer.device).float()/255.
                raw = net(t)
                if isinstance(raw,tuple):
                    raw = raw[0]
                for i,a in enumerate(raw.cpu().numpy()):
                    preds[items[j+i]["id"]] = decode_fire_boxes(a[None], META, conf_thres=.01,fire_channel=4)
            result = dict(stage=stage, epoch=trainer.epoch+1, **score(items,preds))
            history.append(result)
            save(RUN/"selection.json",history)
            print("DEV_RANK", result, flush=True)
            if result["fitness"] > best:
                best = result["fitness"]
                shutil.copyfile(trainer.last,winner)

        model = YOLO(str(initial))
        model.add_callback("on_model_save",rank)
        model.train(data=str(DATA/"board_top_rect384.yaml"), device=0, workers=4,
                    epochs=epochs, batch=batch, imgsz=640, rect=stage==2,
                    project=str(RUN), name=f"stage{stage}", optimizer="SGD",
                    lr0=lr, lrf=.08, cos_lr=True, warmup_epochs=1,
                    mosaic=.8 if stage==1 else 0., multi_scale=.15 if stage==1 else 0.,
                    close_mosaic=4 if stage==1 else 0, scale=.38 if stage==1 else .2,
                    hsv_s=.4,hsv_v=.35, seed=20261227+stage, amp=True, plots=False)
        assert len([v for v in history if v["stage"]==stage]) == epochs
        strip_optimizer(winner)
        initial = winner
        del model
    save(RUN/"freeze.json",dict(sha256=sha(initial), path=str(initial),
        selection=[max((r for r in history if r["stage"]==s), key=lambda r:r["fitness"]) for s in (1,2)]))


if __name__=="__main__":
    train()
