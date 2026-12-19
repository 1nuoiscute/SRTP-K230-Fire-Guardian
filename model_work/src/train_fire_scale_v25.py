"""V25 paired fixed-size / scale-cycle head adaptation from v18 last.

Both arms use the existing approved v20 training membership and identical
schedule, ordering seed and augmentations. Only post-augmentation image size
changes. Exposed validation selects best.pt; last.pt is also evaluated.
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
CYCLE = (480, 640, 800)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def size_for_batch(mode, index):
    if mode not in ("fixed", "cycle") or isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("Invalid arm or batch index")
    return 640 if mode == "fixed" else CYCLE[index % len(CYCLE)]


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

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-batches", type=int, default=0)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.smoke_batches not in (0, 3):
        raise ValueError("Only the three-batch smoke rehearsal is supported")
    if out.exists():
        raise ValueError("Existing experiment output")
    if sha256(START) != START_SHA:
        raise ValueError("Starting checkpoint changed")
    frozen_data = verify_data()
    base = read(START.parents[1] / "experiment_meta.json")["config"]
    base.update(data=str(DATA / "data.yaml"), pretrained=str(START), epochs=EPOCHS, lr0=0.00002,
                seed=20261029, amp=False, multi_scale=0.0, plots=False, verbose=False,
                project=str(out), freeze=23, patience=0, deterministic=True)
    sources = [Path(__file__).name, "data_integrity.py", "backbone_freeze_audit.py",
               "optimizer_cadence_audit.py", "train_scratch_semantic_v16.py"]
    source_bytes = {name: Path(__file__).with_name(name).read_bytes() for name in sources}
    out.mkdir(parents=True)
    snapshot = out / "source_snapshot"
    snapshot.mkdir()
    for name, payload in source_bytes.items():
        (snapshot / name).write_bytes(payload)
    protocol = dict(
        role="Paired V25 scale-cycle hypothesis on exposed development training data",
        started_utc=datetime.now(timezone.utc).isoformat(), source_sha256=START_SHA,
        data_manifest_sha256=DATA_SHA, data_sha256=frozen_data, config=base,
        sizes=dict(fixed=[640], cycle=list(CYCLE)), intended_epochs=EPOCHS,
        smoke_batches=args.smoke_batches, augmentation_seed_policy="Reset Python, NumPy, Torch and nested transform RNGs before each epoch",
        intended_batches_per_arm=EPOCHS * math.ceil(2409 / 8),
        changed_factor_between_arms="Post-augmentation image size only; normalized boxes unchanged",
        source_sha256_by_file={n: hashlib.sha256(b).hexdigest() for n, b in source_bytes.items()},
        environment=dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__),
        evaluation="Both best and last at imgsz=640, conf=.25, iou=.6 on existing image/video comparison. "
                   "No deployment or default change without documented visual gains and regressions.",
        reserved_sources_used=False, quarantined_sources_used=False, independent_test=False, on_board=False)
    write(out / "protocol.json", protocol)
    torch.set_num_threads(2)
    arms = {}
    class SmokeComplete(Exception):
        pass
    for mode in ("fixed", "cycle"):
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
        batches = []
        epochs = []
        augmentation_seeds = []
        control_batches = read(out / "fixed/scale_batches.json") if mode == "cycle" else None
        config = dict(base, name=mode)

        class ScaleTrainer(DetectionTrainer):
            def preprocess_batch(self, batch):
                batch = super().preprocess_batch(batch)
                index = len(batches)
                target = size_for_batch(mode, index)
                shape_before = list(batch["img"].shape[-2:])
                if shape_before != [640, 640]:
                    raise RuntimeError("Expected square 640 augmentation input")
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
                if target != 640:
                    batch["img"] = torch.nn.functional.interpolate(
                        batch["img"], size=(target, target), mode="bilinear", align_corners=False)
                batches.append(dict(batch=index + 1, epoch=self.epoch + 1,
                                    image_count=len(paths), size=target,
                                    files_sha256=fingerprint, augmented_input_sha256=digest.hexdigest()))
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

        def on_batch_end(trainer):
            cadence.on_batch_end(trainer)
            if args.smoke_batches and len(batches) == args.smoke_batches:
                freeze.verify_state(trainer, "smoke_end")
                write(folder / "scale_batches.json", batches)
                raise SmokeComplete()

        def on_start(trainer):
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
            print(f"V25 {mode} epoch={trainer.epoch + 1}/{EPOCHS}, batches={len(batches)}, steps={len(cadence.steps)}", flush=True)

        model.add_callback("on_train_start", on_start)
        model.add_callback("on_train_epoch_start", on_epoch_start)
        model.add_callback("on_train_batch_start", on_batch_start)
        model.add_callback("on_train_batch_end", on_batch_end)
        model.add_callback("on_train_epoch_end", on_epoch_end)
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
        print("V25 arm completed: " + mode, flush=True)
    fixed_batches = read(out / "fixed/scale_batches.json")
    cycle_batches = read(out / "cycle/scale_batches.json")
    for before, after in zip(fixed_batches, cycle_batches):
        for key in ("batch", "epoch", "image_count", "files_sha256", "augmented_input_sha256"):
            if before[key] != after[key]:
                raise RuntimeError("Paired input ordering or augmentations differ")
    for path, expected in frozen_data.items():
        if sha256(Path(path)) != expected:
            raise RuntimeError("Source data changed")
    if sha256(START) != START_SHA:
        raise RuntimeError("Original checkpoint changed")
    result = dict(arms=arms, protocol_sha256=sha256(out / "protocol.json"),
                  paired_augmented_inputs_equal=True, actual_batches_per_arm=len(fixed_batches),
                  reserved_sources_used=False, quarantined_sources_used=False,
                  independent_test=False, on_board=False, completed_utc=datetime.now(timezone.utc).isoformat())
    write(out / ("smoke_complete.json" if args.smoke_batches else "training_complete.json"), result)
    print("V25 paired smoke rehearsal complete" if args.smoke_batches else "V25 paired training complete; evaluation still required", flush=True)


if __name__ == "__main__":
    main()

