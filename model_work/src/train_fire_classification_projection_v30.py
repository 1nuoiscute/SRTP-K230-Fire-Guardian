"""V30 classification gradient projection with the V29 supervision and retention losses unchanged.

Historical V29 r2 is the full-membership retention control; no new contemporaneous arm.
Only conflicting native classification gradients are projected against classification retention.
Both best and last must be evaluated at 640 and 960; no default promotion.
"""
import argparse
import hashlib
import json
import math
import platform
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_integrity import sha256, validate_yolo

ROOT = Path(__file__).resolve().parents[2]
START = ROOT / "model_work/runs/fire-frozen-flame-head-v18-20261003/weights/last.pt"
START_SHA = "2534a8c727157d0333bf7e0b785cd09e950f5e6e0192831947ba26cfe865b3ce"
DATA = Path("D:/SRTP_Datasets/fire_kitchen_source_v20_20261003")
DATA_SHA = "15a509075be0d2ff062894cd7de1160699bbdc7b657d8199bfba77cb80bf36fa"
EPOCHS = 6


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def verify_data():
    import yaml
    manifest = DATA / "build_manifest.json"
    if sha256(manifest) != DATA_SHA:
        raise ValueError("Approved training membership changed")
    meta = read(manifest)
    if meta["independent_kitchen"] or not meta["train_diagnostics_exposed"]:
        raise ValueError("Unexpected dataset role")
    frozen = {str(manifest): DATA_SHA}
    paths = Counter()
    for split, rows, folder in (
        ("train", meta["lineage"], DATA),
        ("val", meta["validation"], Path(meta["base"])),
    ):
        for row in rows:
            image = folder / "images" / split / row["image"]
            label = folder / "labels" / split / (Path(row["image"]).stem + ".txt")
            for path, expected in ((image, row["sha256"]), (label, row["label_sha256"])):
                if sha256(path) != expected:
                    raise ValueError(f"Approved data bytes changed: {path}")
                frozen[str(path)] = expected
            validate_yolo(label.read_text(encoding="utf8"))
            if split == "train":
                paths[image.resolve()] += row["weight"]
    actual = Counter(Path(p).resolve() for p in (DATA / "train.txt").read_text(encoding="utf8").splitlines())
    if actual != paths or len(paths) != 1445 or sum(paths.values()) != 2409 or len(meta["validation"]) != 243:
        raise ValueError("Dataset inventory differs")
    config = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf8"))
    if (Path(config["train"]).resolve() != (DATA / "train.txt").resolve()
            or Path(config["val"]).resolve() != (Path(meta["base"]) / "images/val").resolve()
            or config["nc"] != 1 or config["names"] != {0: "fire"}):
        raise ValueError("Dataset config differs")
    for path in (DATA / "train.txt", DATA / "data.yaml"):
        frozen[str(path)] = sha256(path)
    return frozen


def main():
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from backbone_freeze_audit import FrozenBackboneAudit, is_backbone_key, state_digest
    from optimizer_cadence_audit import OptimizerCadenceAudit
    from train_scratch_semantic_v16 import verify_trainer_reconstruction
    from fire_cross_scale_retention_v28 import preserve_paths as old_preserve_paths
    from fire_classification_projection_v30 import ClassificationProjectionLoss
    from teacher_positive_membership_v29 import freeze_teacher_membership
    from copy import deepcopy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.smoke_batches not in (0, 8):
        raise ValueError("Only the eight-batch smoke rehearsal is supported")
    if out.exists():
        raise ValueError("Existing experiment output")
    if sha256(START) != START_SHA:
        raise ValueError("Starting checkpoint changed")
    frozen_data = verify_data()
    membership=freeze_teacher_membership(DATA,START)
    approved=membership["paths"]
    frozen_data.update(membership["input_sha256"])
    for dependency in (ROOT / "model_work/docs/FIRE_CLASSIFICATION_PROJECTION_V30_PROTOCOL_20261117.md", ROOT / "model_work/runs/fire-teacher-membership-v29-r2-20261117/training_complete.json", ROOT / "model_work/runs/fire-teacher-membership-v29-r2-20261117/native/scale_batches.json"):
        frozen_data[str(dependency)]=sha256(dependency)
    previous=old_preserve_paths(DATA,read(DATA / "build_manifest.json")["lineage"])
    previous_file=ROOT / "model_work/runs/fire-retention-v28-20261117/retention_paths.json"
    if previous!=read(previous_file)["paths"] or len(previous)!=970:raise RuntimeError("V28 historical positive inventory changed")
    frozen_data[str(previous_file)]=sha256(previous_file)
    member_by_name={r["image"]:r for r in membership["rows"]}
    extra_names={Path(p).name for p in approved}-{Path(p).name for p in previous}
    if len(extra_names)!=75:raise RuntimeError("Newly covered positive inventory differs")
    base = read(START.parents[1] / "experiment_meta.json")["config"]
    base.update(data=str(DATA / "data.yaml"), pretrained=str(START), epochs=EPOCHS, lr0=0.00002,
                seed=20261029, amp=False, multi_scale=0.0, plots=False, verbose=False,
                project=str(out), freeze=23, patience=0, deterministic=True, imgsz=960)
    sources = [Path(__file__).name, "data_integrity.py", "backbone_freeze_audit.py",
               "optimizer_cadence_audit.py", "train_scratch_semantic_v16.py", "fire_cross_scale_retention_v28.py", "fire_teacher_loss.py", "teacher_positive_membership_v29.py", "fire_classification_projection_v30.py"]
    source_bytes = {name: Path(__file__).with_name(name).read_bytes() for name in sources}
    out.mkdir(parents=True)
    snapshot = out / "source_snapshot"
    snapshot.mkdir()
    for name, payload in source_bytes.items():
        (snapshot / name).write_bytes(payload)
    protocol = dict(
        role="V30 classification conflict projection; V29 losses and membership unchanged",
        started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=START_SHA,
        data_manifest_sha256=DATA_SHA, data_sha256=frozen_data, config=base,
        sizes=dict(native=[960]), intended_epochs=EPOCHS,
        smoke_batches=args.smoke_batches, augmentation_seed_policy="Reset Python, NumPy, Torch and nested transform RNGs before each epoch",
        intended_batches_per_arm=EPOCHS * math.ceil(2409 / 8),
        historical_control="V29 r2 full-membership retention; same start/data/seed/batch/epochs/LR/loss; only conflicting classification gradient handling changes",
        historical_control_sha256=sha256(ROOT / "model_work/runs/fire-teacher-membership-v29-r2-20261117/training_complete.json"),
        changed_factor_between_arms="Only conflict projection of native960 classification gradient against 640 classification retention; box/DFL gradients unchanged",
        retention=dict(cls_gain=1.0,box_gain=1.0,size=640,student_second_pass_bn_updates=False,teacher_gradients=False),
        source_sha256_by_file={n: hashlib.sha256(b).hexdigest() for n, b in source_bytes.items()},
        environment=dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__),
        evaluation="Both best and last at imgsz=640 and 960, conf=.25, iou=.6 on existing image/video comparison. "
                   "No deployment or default change without documented visual gains and regressions.",
        reserved_sources_used=False, quarantined_sources_used=False, independent_test=False, on_board=False)
    write(out / "protocol.json", protocol)
    write(out / "retention_paths.json",dict(paths=approved,images=len(approved)))
    write(out / "retention_membership.json",membership)
    protocol["runtime_resilience"]=dict(save_raw_ema_optimizer_before_validation=True,release_non_ram_image_buffer=True,train_and_val_batch_unchanged=True)
    protocol["classification_projection"]=dict(rule="g_s - min(dot(g_s,g_r),0)/norm(g_r)^2*g_r + g_r when norm(g_r)>0",parameters=42,nonclassification_unchanged=24,applied_before_clip10=True,amp=False,accumulate=1)
    write(out / "protocol.json",protocol)
    torch.set_num_threads(2)
    arms = {}
    class SmokeComplete(Exception):
        pass
    for mode in ("native",):
        folder = out / mode
        if folder.exists():
            raise ValueError("Arm already exists")
        model = YOLO(str(START))
        reconstruction = verify_trainer_reconstruction(model, START)
        if model.names != {0: "fire"} or len(model.model.model) != 24:
            raise ValueError("Unexpected model contract")
        initial = {k: v.detach().cpu().clone() for k, v in model.model.state_dict().items()}
        fixed = {k: v for k, v in initial.items() if is_backbone_key(k, 23) or ".dfl." in k}
        freeze = FrozenBackboneAudit(model.model, 23, folder / "frozen_feature_audit.json")
        cadence = OptimizerCadenceAudit(folder / "optimizer_cadence_audit.json")
        teacher=deepcopy(model.model.model[23]).eval().requires_grad_(False)
        teacher_state={k:v.detach().cpu().clone() for k,v in teacher.state_dict().items()}
        criterion=None
        retention_epochs=[]
        batches = []
        epochs = []
        augmentation_seeds = []
        control_batches = read(ROOT / "model_work/runs/fire-teacher-membership-v29-r2-20261117/native/scale_batches.json")
        config = dict(base, name=mode)

        class ScaleTrainer(DetectionTrainer):
            def optimizer_step(self):
                if criterion is None:raise RuntimeError("Projection criterion missing")
                criterion.apply_projection(self)
                return super().optimizer_step()

            def preprocess_batch(self, batch):
                batch = super().preprocess_batch(batch)
                index = len(batches)
                target = 960
                shape_before = list(batch["img"].shape[-2:])
                if shape_before != [960, 960] or self.train_loader.dataset.imgsz != 960:
                    raise RuntimeError("Expected native-960 loader and augmentation input")
                paths = [str(Path(p).resolve()) for p in batch["im_file"]]
                fingerprint = hashlib.sha256("\n".join(paths).encode()).hexdigest()
                # Fingerprint the augmented pixels and labels BEFORE interpolation.
                # Matching fingerprints establish identical input augmentation/order.
                digest = hashlib.sha256()
                for key in ("img", "batch_idx", "cls", "bboxes"):
                    value = batch[key].detach().cpu().contiguous()
                    digest.update(key.encode())
                    digest.update(str(tuple(value.shape)).encode())
                    digest.update(value.numpy().tobytes())
                batches.append(dict(batch=index + 1, epoch=self.epoch + 1,
                                    image_count=len(paths), size=target,
                                    files_sha256=fingerprint, augmented_input_sha256=digest.hexdigest(),
                                    files=[Path(p).name for p in paths]))
                if control_batches is not None:
                    for key in ("batch", "epoch", "image_count", "files_sha256", "augmented_input_sha256"):
                        if batches[-1][key] != control_batches[index][key]:
                            raise RuntimeError(f"Paired augmented input mismatch at batch {index + 1}: {key}")
                return batch

        def on_epoch_start(trainer):
            import random
            import numpy as np
            seed = 20261029 + 1009 * trainer.epoch
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            seen = set()
            seeded = []
            def reset_transform(transform):
                if transform is None or id(transform) in seen:
                    return
                seen.add(id(transform))
                setter = getattr(transform, "set_random_seed", None)
                if callable(setter):
                    setter(seed)
                    seeded.append(type(transform).__name__)
                children = getattr(transform, "transforms", [])
                if isinstance(children, (list, tuple)):
                    for child in children:
                        reset_transform(child)
                reset_transform(getattr(transform, "transform", None))
            reset_transform(trainer.train_loader.dataset.transforms)
            augmentation_seeds.append(dict(epoch=trainer.epoch + 1, seed=seed, nested_seeded=seeded))
            write(folder / "augmentation_seed_audit.json", augmentation_seeds)

        def verify_retention(trainer,stage):
            if criterion is None:raise RuntimeError("Missing consistency criterion")
            if any(not torch.equal(v.detach().cpu(),teacher_state[k]) or v.requires_grad for k,v in teacher.state_dict().items()):
                raise RuntimeError("Teacher parameters or BN buffers changed")
            if any(p.grad is not None or p.requires_grad for p in teacher.parameters()):raise RuntimeError("Teacher gradient leak")
            values=criterion.samples
            if len(values)!=len(batches) or not all(v["bn_unchanged"] for v in values):raise RuntimeError("Retention call or BN audit incomplete")
            retained=sum(v["preserved_images"] for v in values)
            if retained==0:raise RuntimeError("No eligible legacy positives reached consistency loss")
            newly_covered=sum(v["newly_covered_images"] for v in values)
            origins=Counter()
            for value in values:origins.update(value["preserved_origins"])
            if stage=="epoch_end" and (retained,newly_covered)!=(1525*(trainer.epoch+1),555*(trainer.epoch+1)):
                raise RuntimeError("Actual positive retention coverage differs from weighted membership")
            record=dict(stage=stage,epoch=trainer.epoch+1,batches=len(values),eligible_images=retained,
                        newly_covered_images=newly_covered,preserved_origins=dict(origins),
                        teacher_unchanged=True,teacher_gradients_absent=True,student_second_pass_bn_unchanged=True,
                        mean_cls_kl=sum(v["cls_kl"] for v in values)/len(values),mean_box_kl=sum(v["box_kl"] for v in values)/len(values))
            retention_epochs.append(record)
            write(folder / "retention_audit.json",dict(checks=retention_epochs,batches=values))
            records=criterion.projection_records
            if len(records)!=len(batches):raise RuntimeError("Missing projected optimizer steps")
            write(folder / "classification_projection_audit.json",dict(steps=len(records),projected_steps=sum(v["projected"] for v in records),records=records))

        recovery_records=[]
        def save_recovery_and_release(trainer,stage):
            import gc,random
            import numpy as np
            directory=folder / "recovery"
            directory.mkdir(parents=True,exist_ok=True)
            path=directory / (f"epoch_{trainer.epoch+1:02d}_{stage}.pt")
            if path.exists():raise RuntimeError("Recovery snapshot already exists")
            snapshot=dict(epoch=trainer.epoch+1,stage=stage,actual_batches=cadence.batches,
                          actual_optimizer_steps=len(cadence.steps),source_sha256=START_SHA,
                          protocol_sha256=sha256(out / "protocol.json"),
                          model_state=trainer.model.state_dict(),ema_state=trainer.ema.ema.state_dict(),
                          ema_updates=trainer.ema.updates,optimizer_state=trainer.optimizer.state_dict(),
                          scheduler_state=trainer.scheduler.state_dict(),scaler_state=trainer.scaler.state_dict(),
                          python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                          cuda_rng=torch.cuda.get_rng_state_all())
            with path.open("xb") as stream:torch.save(snapshot,stream)
            del snapshot
            dataset=trainer.train_loader.dataset
            if dataset.cache=="ram":raise RuntimeError("Recovery expects original cache=false training")
            cached=sum(im is not None for im in dataset.ims)
            released=sum(im.nbytes for im in dataset.ims if im is not None)
            for index in range(len(dataset.ims)):
                dataset.ims[index]=None;dataset.im_hw0[index]=None;dataset.im_hw[index]=None
            dataset.buffer.clear()
            gc.collect();torch.cuda.empty_cache()
            recovery_records.append(dict(epoch=trainer.epoch+1,stage=stage,path=str(path),sha256=sha256(path),
                                         actual_optimizer_steps=len(cadence.steps),released_images=cached,released_image_bytes=released))
            write(folder / "recovery_index.json",recovery_records)
            print(f"V30 recovery saved: epoch={trainer.epoch+1}, stage={stage}, cached_images_released={cached}",flush=True)

        def on_batch_end(trainer):
            if criterion is None or len(criterion.samples)!=len(batches):raise RuntimeError("Retention call inventory differs")
            files=batches[-1]["files"]
            selected=[name for name in files if name in member_by_name]
            sample=criterion.samples[-1]
            if sample["preserved_images"]!=len(selected):raise RuntimeError("Actual positive mask differs from teacher membership")
            sample.update(preserved_image_names=selected,
                          newly_covered_images=sum(name in extra_names for name in selected),
                          preserved_origins=dict(Counter(member_by_name[name]["origin"] for name in selected)))
            if criterion.pending is not None or len(criterion.projection_records)!=len(batches):raise RuntimeError("Projection/update inventory differs")
            cadence.on_batch_end(trainer)
            if args.smoke_batches and len(batches) == args.smoke_batches:
                freeze.verify_state(trainer, "smoke_end")
                verify_retention(trainer,"smoke_end")
                save_recovery_and_release(trainer,"smoke")
                write(folder / "scale_batches.json", batches)
                raise SmokeComplete()

        def on_start(trainer):
            nonlocal criterion
            live = trainer.model.state_dict()
            if live.keys() != initial.keys() or any(not torch.equal(v.detach().cpu(), initial[k]) for k, v in live.items()):
                raise RuntimeError("Actual training initialization differs from v18")
            for name, parameter in trainer.model.named_parameters():
                if parameter.requires_grad == (is_backbone_key(name, 23) or ".dfl." in name):
                    raise RuntimeError("Unexpected trainable parameters")
            if trainer.accumulate != 1:
                raise RuntimeError("Unexpected accumulation")
            freeze.on_start(trainer)
            cadence.attach(trainer.optimizer)
            criterion=ClassificationProjectionLoss(trainer.model,teacher.to(trainer.device),approved,cls_gain=1.,box_gain=1.)
            trainer.model.criterion=criterion
            write(folder / "initialization_audit.json",
                  dict(exact_v18_state_equal=True, source_sha256=START_SHA, state_sha256=state_digest(initial),
                       reconstruction=reconstruction, frozen_feature_blocks=23))

        def on_batch_start(trainer):
            for block in trainer.model.model[:23]:
                for child in block.modules():
                    if isinstance(child, torch.nn.BatchNorm2d):
                        child.eval()
            freeze.on_batch_start(trainer)

        def on_epoch_end(trainer):
            freeze.on_epoch_end(trainer)
            verify_retention(trainer,"epoch_end")
            live = trainer.model.state_dict()
            if any(v.is_floating_point() and not torch.isfinite(v).all() for v in live.values()):
                raise RuntimeError("Nonfinite learned weights")
            if any(not torch.equal(live[k].detach().cpu(), v) for k, v in fixed.items()):
                raise RuntimeError("Frozen feature/DFL changed")
            changed = [k for k in live if k.startswith("model.23.") and k.endswith(".weight")
                       and not torch.equal(live[k].detach().cpu(), initial[k])]
            if not changed:
                raise RuntimeError("Head did not update")
            if trainer.ema is None:
                raise RuntimeError("Missing EMA")
            with torch.no_grad():
                ema = trainer.ema.ema.state_dict()
                for key, value in fixed.items():
                    ema[key].copy_(value.to(ema[key]))
            cadence.on_epoch_end(trainer)
            epochs.append(dict(epoch=trainer.epoch + 1, changed_head_weight_tensors=len(changed),
                               actual_optimizer_steps=len(cadence.steps), fixed_state_unchanged=True))
            write(folder / "scale_batches.json", batches)
            write(folder / "head_update_audit.json", epochs)
            print(f"V30 {mode} epoch={trainer.epoch + 1}/{EPOCHS}, batches={len(batches)}, steps={len(cadence.steps)}", flush=True)

        model.add_callback("on_train_start", on_start)
        model.add_callback("on_train_epoch_start", on_epoch_start)
        model.add_callback("on_train_batch_start", on_batch_start)
        model.add_callback("on_train_batch_end", on_batch_end)
        model.add_callback("on_train_epoch_end", on_epoch_end)
        model.add_callback("on_train_epoch_end", lambda trainer:save_recovery_and_release(trainer,"pre_validation"))
        try:
            model.train(trainer=ScaleTrainer, **config)
        except SmokeComplete:
            if not args.smoke_batches:
                raise
        except Exception as error:
            write(out / (mode + "_failed.json"), dict(type=type(error).__name__, message=str(error)))
            raise
        finally:
            cadence.close()
        if args.smoke_batches:
            if len(batches) != args.smoke_batches or len(cadence.steps) != args.smoke_batches:
                raise RuntimeError("Smoke rehearsal update budget differs")
            arms[mode] = dict(actual_batches=len(batches), actual_optimizer_steps=len(cadence.steps),
                              candidate_training=False, scale_batches_sha256=sha256(folder / "scale_batches.json"))
            continue
        expected = EPOCHS * math.ceil(2409 / 8)
        if len(epochs) != EPOCHS or len(batches) != expected or cadence.batches != expected or len(cadence.steps) != expected:
            raise RuntimeError("Incomplete epoch/batch/update budget")
        checkpoints = {}
        for filename in ("best.pt", "last.pt"):
            path = folder / "weights" / filename
            state = YOLO(str(path)).model.state_dict()
            if any(not torch.equal(state[k].detach().cpu(), v) for k, v in fixed.items()):
                raise RuntimeError("Serialized fixed state changed")
            changed = sum(k.startswith("model.23.") and k.endswith(".weight")
                          and not torch.equal(v.detach().cpu(), initial[k]) for k, v in state.items())
            if not changed:
                raise RuntimeError("Saved checkpoint did not learn")
            checkpoints[filename] = dict(sha256=sha256(path), changed_head_weight_tensors=changed)
        arms[mode] = dict(config=config, actual_batches=len(batches), actual_optimizer_steps=len(cadence.steps),
                          scale_counts=dict(Counter(r["size"] for r in batches)), checkpoints=checkpoints,
                          scale_batches_sha256=sha256(folder / "scale_batches.json"), frozen_state_equal=True)
        write(folder / "experiment_meta.json", arms[mode])
        print("V30 arm completed: " + mode, flush=True)
    for path, expected in frozen_data.items():
        if sha256(Path(path)) != expected:
            raise RuntimeError("Source data changed")
    if sha256(START) != START_SHA:
        raise RuntimeError("Original checkpoint changed")
    result = dict(arms=arms, protocol_sha256=sha256(out / "protocol.json"),
                  native_loader_size=960, actual_batches_per_arm=len(batches),
                  historical_control_only=True, paired_augmented_inputs_equal=True, replay_verified_batches=len(batches),
                  reserved_sources_used=False, quarantined_sources_used=False,
                  independent_test=False, on_board=False, completed_utc=datetime.now(timezone.utc).isoformat())
    write(out / ("smoke_complete.json" if args.smoke_batches else "training_complete.json"), result)
    print("V30 native smoke rehearsal complete" if args.smoke_batches else "V30 native training complete; evaluation still required", flush=True)


if __name__ == "__main__":
    main()

