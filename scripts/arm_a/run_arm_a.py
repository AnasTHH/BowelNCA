#!/usr/bin/env python3
"""Arm A pilot runner for the Xavier (research account, Python 3.8, sci venv).

Subcommands, run in this order (each writes only under --work, never into Git):

  shape       body extents of the development cases -> model shape (aggregate output)
  preprocess  plan section 4 for every development case -> <work>/derived/<case>.npz
  probe       a few training steps: seconds per step and peak GPU memory
  train       train on a partition (default train20) for --epochs, checkpoint + resume
  evaluate    predict a partition (default selection30), map to the original grid (D28),
              Dice and HD95 with the single evaluator (bowelnca.metrics)
  analyze     exploratory failure analysis of selection30 and train20 (plan 7.3)
  overlays    QC montages of every development scan (plan 4.9), after analyze
  axes        body axes from organ positions (the headers do not match the coronal protocol)
  regions     Dice by body region from the stored masks, after analyze and axes
  context     Arm D class labels -> <work>/derived-armd/<case>.npz (needed once before --arm D)
  review      private PDF: the five lowest cases, then --extra-cases
  slices      Dice and recall by coronal slice (train20 and selection30), after analyze and axes
  shift       tests whether the position on the slice grid loses the back of the volume
  isolated    private CSV and PDF of isolated small-bowel labels; edits nothing
  compare     paired per-case differences between --run-id and --baseline, after analyze of both
  brightness  recall on dark and bright bowel, alone or paired with --baseline, after analyze

Stdout carries only aggregate lines (counts, shapes, timings, summary
statistics). Per-case results, which name case IDs, go to private files under
--work. Nothing here touches test data: the partition file lists development
cases only, and the data directory holds only the 50 transferred cases.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))

import numpy as np  # noqa: E402

from bowelnca import arm_a as AA  # noqa: E402
from bowelnca import preprocess as PP  # noqa: E402

SEED = 42
V2_NETS = ("v2", "unet")       # networks of D39, trained by run_v2.py; the steps after training handle them here
# HD95 stays the exact brute force of bowelnca.metrics (D33); only its runaway guard is raised. Full-resolution
# bowel surfaces exceed the 250e6 default (about 3e9 pairs per direction), and memory stays bounded by its tiles.
EVAL_MAX_PAIRS = 100_000_000_000


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_clean(path):
    try:
        return subprocess.check_output(["git", "-C", path, "status", "--porcelain"], text=True).strip() == ""
    except (OSError, subprocess.CalledProcessError):
        return False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_private_json(path, obj):
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)


def load_partitions(path):
    with open(path) as f:
        p = json.load(f)
    if p.get("schema") != "bowelnca.dev-partitions/1" or "test52" in p["partitions"]:
        sys.exit("refused: not a development-only partition file")
    return p


def case_paths(args, case):
    return (os.path.join(args.data, args.image_pattern.format(case=case)),
            os.path.join(args.data, args.label_pattern.format(case=case)))


def load_canonical(path, is_label):
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(path))
    arr = np.asanyarray(img.dataobj)
    arr = np.asarray(arr, dtype=np.int16 if is_label else np.float32)
    return arr, img.affine.astype(np.float64)


def load_original(path, is_label):
    import nibabel as nib
    img = nib.load(path)
    arr = np.asarray(np.asanyarray(img.dataobj), dtype=np.int16 if is_label else np.float32)
    return arr, img.affine.astype(np.float64)


# --------------------------------------------------------------------------


def cmd_shape(args):
    parts = load_partitions(args.partitions)
    exts = []
    for case in parts["partitions"]["development50"]:
        ip, _ = case_paths(args, case)
        img, aff = load_canonical(ip, False)
        exts.append(PP.body_extent(img, aff, n4=PP.n4_correct))
    shape = AA.model_shape_for(exts)
    arr = np.array(exts)
    print("CASES:", len(exts))
    print("BODY_EXTENT_MIN:", arr.min(axis=0).tolist(), "MAX:", arr.max(axis=0).tolist(),
          "MEDIAN:", np.median(arr, axis=0).tolist())
    print("MODEL_SHAPE:", list(shape))
    write_private_json(os.path.join(args.work, "model_shape.json"),
                       {"model_shape": list(shape), "time": now(), "preprocess": PP.PREPROCESS_VERSION})


def cmd_preprocess(args):
    parts = load_partitions(args.partitions)
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    out_dir = os.path.join(args.work, "derived")
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    n_ok, t0 = 0, time.time()
    for case in parts["partitions"]["development50"]:
        dst = os.path.join(out_dir, case + ".npz")
        if os.path.exists(dst):
            n_ok += 1
            continue
        ip, lp = case_paths(args, case)
        img, aff = load_canonical(ip, False)
        lab, laff = load_canonical(lp, True)
        if img.shape != lab.shape or not np.allclose(aff, laff, atol=1e-4):
            sys.exit("refused: image and label grids differ for a case")
        pre = PP.preprocess_case(img, lab, aff, shape)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, image=pre.image, label=pre.label, body=pre.body, valid=pre.valid,
                            affine=pre.affine, history=json.dumps(pre.history))
        os.replace(tmp, dst)
        n_ok += 1
    print("PREPROCESSED:", n_ok, "of", len(parts["partitions"]["development50"]),
          "MODEL_SHAPE:", list(shape), "SECONDS:", int(time.time() - t0))


def cmd_context(args):
    """Arm D class labels on the derived grid; class 1 must equal the stored binary label exactly."""
    parts = load_partitions(args.partitions)
    out_dir = os.path.join(args.work, "derived-armd")
    os.makedirs(out_dir, mode=0o700, exist_ok=True)
    counts = np.zeros(AA.ARMS["D"], dtype=np.int64)
    cases = parts["partitions"]["development50"]
    for case in cases:
        z = np.load(os.path.join(args.work, "derived", case + ".npz"))
        lab, aff = load_canonical(case_paths(args, case)[1], True)
        ctx = PP.context_label(lab, aff, z["label"].shape, json.loads(str(z["history"]))["crop_start"])
        if not np.array_equal(ctx == 1, z["label"] > 0):
            sys.exit("refused: the class labels do not reproduce the stored target")
        counts += np.bincount(ctx.ravel(), minlength=len(counts))
        dst = os.path.join(out_dir, case + ".npz")
        np.savez_compressed(dst + ".tmp.npz", label=ctx)
        os.replace(dst + ".tmp.npz", dst)
    print("CONTEXT: %d of %d cases, target identical; voxel share background/target/lower GI/upper GI: %s" % (
        len(cases), len(cases), [round(float(v), 4) for v in counts / counts.sum()]))


def load_set(args, cases, arm="A", clahe=False):
    """Stored cases; ``clahe`` adds the contrast step of D37 to the image the model sees."""
    out = []
    for case in cases:
        z = np.load(os.path.join(args.work, "derived", case + ".npz"))
        lab = z["label"] if arm != "D" else np.load(os.path.join(args.work, "derived-armd", case + ".npz"))["label"]
        img = AA.clahe_inplane(z["image"], z["valid"]) if clahe else z["image"]
        out.append({"case": case, "image": img, "label": lab, "valid": z["valid"],
                    "affine": z["affine"]})
    return out


def run_config(run_dir):
    """What a run was trained as, from its own record: arm, total channels and whether the input had CLAHE."""
    with open(os.path.join(run_dir, "run.json")) as f:
        rec = json.load(f)
    if rec["arm"] in V2_NETS:
        return rec["arm"], None, False
    return rec["arm"], rec["model_config"]["model.channel_n"], bool(rec.get("clahe"))


def predict(torch, dev, model, item, arm):
    """Probabilities on the model grid: ``(h, w, d)``, or ``(4, h, w, d)`` for Arm D; padding is background."""
    x = torch.from_numpy(np.ascontiguousarray(item["image"]))[None, ..., None].to(dev)
    with torch.no_grad():
        logits = model(x)["logits"][0]
        if arm != "D":
            return torch.sigmoid(logits)[..., 0].float().cpu().numpy().astype(np.float64) * (item["valid"] > 0)
        prob = torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64)
    prob[item["valid"] == 0] = (1.0, 0.0, 0.0, 0.0)
    return np.moveaxis(prob / prob.sum(axis=-1, keepdims=True), -1, 0)


def to_original(prob, item, tgt, arm):
    """D28: probabilities mapped linearly to the original grid, then threshold, or argmax for Arm D."""
    from bowelnca import inverse as INV
    src = INV.Grid(tuple(prob.shape[-3:]), item["affine"])
    if arm != "D":
        return INV.map_binary_prediction(prob, src, tgt, policy=INV.ThresholdPolicy(), outside="fill", fill=0.0)
    return INV.map_arm_d_prediction(prob, src, tgt, outside="fill", fill=(1.0, 0.0, 0.0, 0.0))


def setup(args, shape, arm="A", channels=None):
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if arm in V2_NETS:
        from bowelnca import nets_v2
        return torch, dev, None, nets_v2.build(arm).to(dev), None
    cfg = AA.model_config(shape, dev, patch_inplane=args.patch_inplane, patch_z=args.patch_z, arm=arm,
                          channels=channels)
    if arm == "D":                                     # upstream has no exclusive-class loss
        cfg["trainer.losses"], cfg["trainer.losses.parameters"] = ["bowelnca.arm_a.arm_d_loss"], [{}]
        cfg["trainer.loss_weights"] = [1.0]
    Model, Loss = AA.load_upstream(args.upstream)
    model = Model(cfg).to(dev)
    loss_f = Loss(cfg) if arm != "D" else AA.arm_d_loss
    return torch, dev, cfg, model, loss_f


def augmented(item, seed, slice_shift=0):
    """One augmented (image, label, real slices) from its own seed, whatever the thread timing."""
    rng = np.random.default_rng(seed)
    for _ in range(5):
        img, lab, val = AA.augment(item["image"], item["label"], item["valid"], AA.sample_aug(rng, slice_shift))
        if not AA.crops_target(item["label"], lab):
            return img, lab, val.any(axis=(0, 1))
    return item["image"], item["label"], item["valid"].any(axis=(0, 1))


def epoch_batches(pool, rng, data, batch_size, ahead=2, slice_shift=0):
    """Yield one epoch of augmented NumPy batches, prepared ``ahead`` batches early on ``pool`` threads.

    Order and seeds are drawn from ``rng`` up front. SciPy releases the GIL, so threads run in parallel."""
    idx = list(range(len(data)))
    rng.shuffle(idx)
    seeds = [int(v) for v in rng.integers(0, 2 ** 63 - 1, size=len(idx))]
    jobs = [list(zip(idx, seeds))[i:i + batch_size] for i in range(0, len(idx), batch_size)]
    queue = []
    for job in jobs:
        queue.append([pool.submit(augmented, data[j], sd, slice_shift) for j, sd in job])
        if len(queue) > ahead:
            yield [f.result() for f in queue.pop(0)]
    for futures in queue:
        yield [f.result() for f in futures]


def to_tensors(torch, dev, batch, arm="A", mark_padding=False):
    """Model input and target; ``mark_padding`` adds the channel that ``loss_without_padding`` reads."""
    xs, ys = [], []
    for img, lab, real in batch:
        xs.append(torch.from_numpy(np.ascontiguousarray(img))[..., None])
        y = np.eye(AA.ARMS["D"], dtype=np.float32)[lab] if arm == "D" else lab.astype(np.float32)[..., None]
        if mark_padding:
            y = np.concatenate([y, np.broadcast_to(real[:, None], y.shape[:3] + (1,)).astype(np.float32)], axis=-1)
        ys.append(torch.from_numpy(np.ascontiguousarray(y)))
    return torch.stack(xs).to(dev), torch.stack(ys).to(dev)


def environment(torch, dev):
    env = {"python": platform.python_version(), "machine": platform.machine(), "torch": torch.__version__,
           "numpy": np.__version__, "device": dev}
    if dev == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
        env["cuda"] = torch.version.cuda
    return env


def cmd_probe(args):
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    parts = load_partitions(args.partitions)
    data = load_set(args, parts["partitions"]["train20"], args.arm, args.clahe)
    torch, dev, cfg, model, loss_f = setup(args, shape, args.arm, args.channels)
    opt = torch.optim.Adam(model.parameters(), lr=AA.UPSTREAM_DEFAULTS["lr"],
                           betas=AA.UPSTREAM_DEFAULTS["betas"])
    rng = np.random.default_rng(SEED)
    masked = args.slice_shift > 0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, losses, t_loop = [], [], None

    def stream():
        while True:
            yield from epoch_batches(pool, rng, data, args.batch_size, slice_shift=args.slice_shift)

    pool = ThreadPoolExecutor(args.workers)
    batches = stream()
    for step in range(args.steps):
        if step == args.steps // 4:
            t_loop = time.time()                       # pace without warm-up, data preparation included
        x, y = to_tensors(torch, dev, next(batches), args.arm, masked)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        opt.zero_grad()
        out = model(x, y, 1)
        loss, _ = AA.loss_without_padding(loss_f, out) if masked else loss_f(**out)
        loss.backward()
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t)
        losses.append(float(loss.detach()))
        if not np.isfinite(losses[-1]):
            sys.exit("refused: non-finite loss at step %d" % (step + 1))
    pace = (time.time() - t_loop) / (args.steps - args.steps // 4)
    pool.shutdown()
    model.eval()
    with torch.no_grad():
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        model(x[:1].clone())
        if dev == "cuda":
            torch.cuda.synchronize()
        infer = time.time() - t
    sps = float(np.median(times[1:])) if len(times) > 1 else times[0]
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
    epochs, spe = AA.epochs_within(args.budget_hours, pace, len(parts["partitions"]["train20"]),
                                   args.batch_size)
    rec = {"time": now(), "arm": args.arm, "model_shape": list(shape), "batch_size": args.batch_size,
           "patch": [args.patch_inplane, args.patch_z], "steps": args.steps,
           "slice_shift": args.slice_shift, "clahe": args.clahe, "channels": args.channels,
           "seconds_per_step_median": sps, "loop_seconds_per_step": pace, "workers": args.workers,
           "first_step_seconds": times[0],
           "inference_seconds_full_volume": infer, "peak_gpu_mem_gib": peak,
           "loss_first": losses[0], "loss_last": losses[-1],
           "parameters": int(sum(p.numel() for p in model.parameters())),
           "epochs_within_budget": epochs, "steps_per_epoch": spe, "budget_hours": args.budget_hours,
           "environment": environment(torch, dev), "upstream_head": git_head(args.upstream),
           "code_head": git_head(os.path.dirname(os.path.dirname(HERE)))}
    write_private_json(os.path.join(args.work, "probe-%s.json" % rec["time"].replace(":", "")), rec)
    print("PROBE:", json.dumps({k: rec[k] for k in ("arm", "model_shape", "batch_size", "patch",
                                                       "seconds_per_step_median", "loop_seconds_per_step",
                                                       "workers", "first_step_seconds",
                                                       "inference_seconds_full_volume", "peak_gpu_mem_gib",
                                                       "parameters", "epochs_within_budget",
                                                       "steps_per_epoch", "loss_first", "loss_last")}))


def cmd_train(args):
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    parts = load_partitions(args.partitions)
    cases = parts["partitions"][args.partition]
    data = load_set(args, cases, args.arm, args.clahe)
    torch, dev, cfg, model, loss_f = setup(args, shape, args.arm, args.channels)
    d = AA.UPSTREAM_DEFAULTS
    opt = torch.optim.Adam(model.parameters(), lr=d["lr"], betas=d["betas"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=d["lr_gamma_per_epoch"])
    ema = AA.EMA(model, d["ema_decay"])
    run_dir = os.path.join(args.work, "runs", args.run_id)
    ckpt = os.path.join(run_dir, "checkpoint.pt")
    start_epoch, log, masked = 0, [], args.slice_shift > 0
    if os.path.exists(ckpt):
        if run_config(run_dir) != (args.arm, args.channels, args.clahe):
            sys.exit("refused: this run was started with another arm, channel count or contrast setting")
        with open(os.path.join(run_dir, "run.json")) as f:
            if json.load(f).get("slice_shift", 0) != args.slice_shift:
                sys.exit("refused: this run was started with another slice shift")
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"])
        ema.model.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_epoch, log = st["epoch"], st["log"]
        rng = np.random.default_rng(SEED + start_epoch)
        print("RESUMED_AT_EPOCH:", start_epoch, flush=True)
    else:
        os.makedirs(run_dir, mode=0o700, exist_ok=False)
        rng = np.random.default_rng(SEED)
        write_private_json(os.path.join(run_dir, "run.json"), {
            "run_id": args.run_id, "arm": args.arm, "started": now(), "partition": args.partition,
            "n_train": len(cases), "epochs": args.epochs, "batch_size": args.batch_size,
            "seed": SEED, "workers": args.workers, "model_shape": list(shape), "model_config": cfg,
            "upstream_defaults": {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()},
            "augmentation": {k: (list(v) if isinstance(v, tuple) else v) for k, v in AA.AUGMENTATION.items()},
            "slice_shift": args.slice_shift, "padded_slices_in_loss": not masked,
            "clahe": AA.CLAHE if args.clahe else None,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "split_manifest_sha256": parts.get("split_manifest_sha256"),
            "partitions_sha256": sha256_file(args.partitions),
            "preprocess": PP.PREPROCESS_VERSION, "arm_a": AA.ARM_A_VERSION,
            "code_head": git_head(os.path.dirname(os.path.dirname(HERE))),
            "code_clean": git_clean(os.path.dirname(os.path.dirname(HERE))),
            "upstream_head": git_head(args.upstream), "upstream_clean": git_clean(args.upstream),
            "environment": environment(torch, dev)})
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    deadline = t_start + args.max_hours * 3600
    model.train()
    if masked:
        span, ok = range(-args.slice_shift, args.slice_shift + 1), []
        for item in data:
            ok += [not AA.crops_target(item["label"], AA.shift_slices(item["label"], s)) for s in span]
        print("SLICE_SHIFT: range +/-%d, padded slices left out of the loss, %.3f of case and shift pairs keep "
              "95 %% of the target" % (args.slice_shift, float(np.mean(ok))), flush=True)
    print("INPUT: arm %s, %d channels (%d hidden), %d parameters, CLAHE %s" % (
        args.arm, args.channels, args.channels - 1 - AA.ARMS[args.arm], sum(p.numel() for p in model.parameters()),
        json.dumps(AA.CLAHE) if args.clahe else "off"), flush=True)
    pool = ThreadPoolExecutor(args.workers)
    for epoch in range(start_epoch, args.epochs):
        ep_losses = []
        for batch in epoch_batches(pool, rng, data, args.batch_size, slice_shift=args.slice_shift):
            x, y = to_tensors(torch, dev, batch, args.arm, masked)
            opt.zero_grad()
            out = model(x, y, 1)
            loss, _ = AA.loss_without_padding(loss_f, out) if masked else loss_f(**out)
            loss.backward()
            opt.step()
            v = float(loss.detach())
            if not np.isfinite(v):
                sys.exit("refused: non-finite loss in epoch %d" % (epoch + 1))
            ep_losses.append(v)
        sched.step()
        ema.update(model)
        log.append([epoch + 1, float(np.mean(ep_losses))])
        last = epoch + 1 == args.epochs
        if (epoch + 1) % args.checkpoint_every == 0 or last or time.time() > deadline:
            torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "epoch": epoch + 1, "log": log}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else None
            print("EPOCH: %d/%d loss %.4f elapsed_h %.2f peak_gib %s" % (
                epoch + 1, args.epochs, log[-1][1], (time.time() - t_start) / 3600,
                "%.2f" % peak if peak is not None else "n/a"), flush=True)
        if time.time() > deadline and not last:
            print("STOPPED_AT_WALL_CLOCK_LIMIT: epoch", epoch + 1, "(resume with the same command)")
            return
    torch.save(ema.model.state_dict(), os.path.join(run_dir, "final_ema.pt"))
    print("TRAINED:", args.epochs, "epochs; final mean loss %.4f" % log[-1][1])


def cmd_evaluate(args):
    from bowelnca import inverse as INV
    from bowelnca import metrics as MET
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    parts = load_partitions(args.partitions)
    cases = parts["partitions"][args.partition]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    arm, channels, clahe = run_config(run_dir)
    torch, dev, cfg, model, _ = setup(args, shape, arm, channels)
    model.load_state_dict(torch.load(os.path.join(run_dir, "final_ema.pt"), map_location=dev))
    model.eval()
    policy = INV.ThresholdPolicy()
    results, times, t0 = [], [], time.time()
    for item in load_set(args, cases, clahe=clahe):
        t = time.time()
        prob = predict(torch, dev, model, item, arm)
        times.append(time.time() - t)
        _, lp = case_paths(args, item["case"])
        ref_lab, ref_aff = load_original(lp, True)
        tgt = INV.Grid(tuple(ref_lab.shape), ref_aff)
        mapped = to_original(prob, item, tgt, arm)
        ref = ref_lab == PP.TARGET_SOURCE_LABEL
        results.append(MET.evaluate_case(item["case"], mapped.target_mask, ref, tgt,
                                         max_pairs=EVAL_MAX_PAIRS))
        print("EVAL_PROGRESS: %d/%d mean_dice_so_far %.4f elapsed_min %.1f" % (
            len(results), len(cases), float(np.mean([r.dice for r in results])), (time.time() - t0) / 60),
            flush=True)
    summary = MET.summarize(results)
    dice = np.array([r.dice for r in results])
    boot = np.random.default_rng(SEED)
    means = [float(np.mean(boot.choice(dice, size=len(dice), replace=True))) for _ in range(2000)]
    agg = {"partition": args.partition, "n": len(results), "dice_mean": float(dice.mean()),
           "dice_sd": float(dice.std(ddof=1)) if len(dice) > 1 else None,
           "dice_median": float(np.median(dice)), "dice_min": float(dice.min()), "dice_max": float(dice.max()),
           "dice_mean_ci95_bootstrap": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
           "hd95_median_mm": summary.hd95_statistics.median if hasattr(summary.hd95_statistics, "median") else None,
           "n_empty_prediction": summary.n_empty_prediction,
           "inference_seconds_median": float(np.median(times)), "arm": arm,
           "threshold_policy": policy.as_dict() if arm != "D" else "argmax"}
    write_private_json(os.path.join(run_dir, "eval-%s.json" % args.partition), {
        "aggregate": agg, "time": now(), "hd95_max_pairs": EVAL_MAX_PAIRS,
        "code_head": git_head(os.path.dirname(os.path.dirname(HERE))),
        "cases": [{"case": r.case_id, "dice": r.dice, "hd95": r.hd95, "hd95_status": r.hd95_status,
                   "prediction_empty": r.prediction_empty} for r in results]})
    print("EVAL:", json.dumps(agg))


def cmd_analyze(args):
    """Failure analysis (plan 7.3) on the original grid; also stores masks for ``overlays``."""
    from bowelnca import failure_analysis as FA
    from bowelnca import inverse as INV
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    parts = load_partitions(args.partitions)["partitions"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    out_path = os.path.join(run_dir, "failure-analysis.json")
    if os.path.exists(out_path):
        sys.exit("refused: the failure analysis already exists for this run")
    arm, channels, clahe = run_config(run_dir)
    torch, dev, cfg, model, _ = setup(args, shape, arm, channels)
    log = torch.load(os.path.join(run_dir, "checkpoint.pt"), map_location="cpu")["log"]
    model.load_state_dict(torch.load(os.path.join(run_dir, "final_ema.pt"), map_location=dev))
    model.eval()
    pred_dir = os.path.join(run_dir, "predictions")
    os.makedirs(pred_dir, mode=0o700, exist_ok=True)
    policy, report, private = INV.ThresholdPolicy(), {}, {}
    if set(parts["train20"]) & set(parts["selection30"]):
        sys.exit("refused: train20 and selection30 overlap")
    for name in ("selection30", "train20"):
        stats, spacings = [], []
        for item in load_set(args, parts[name], clahe=clahe):
            prob = predict(torch, dev, model, item, arm)
            np.savez_compressed(os.path.join(pred_dir, item["case"] + ".npz"),
                                pred=prob > policy.threshold if arm != "D" else np.argmax(prob, axis=0) == 1)
            _, lp = case_paths(args, item["case"])
            lab, aff = load_original(lp, True)
            mapped = to_original(prob, item, INV.Grid(tuple(lab.shape), aff), arm)
            full = mapped.probabilities if arm != "D" else mapped.probabilities[1]
            spacing = tuple(float(v) for v in np.linalg.norm(aff[:3, :3], axis=0))
            stats.append(FA.case_stats(full, lab, spacing, int(np.argmax(spacing)), policy.threshold,
                                       None if arm != "D" else mapped.classes))
            spacings.append(round(min(spacing), 2))
            print("ANALYZE_PROGRESS: %s %d/%d" % (name, len(stats), len(parts[name])), flush=True)
        report[name] = FA.aggregate(stats)
        report[name]["dice_by_inplane_spacing"] = {
            "%.2f" % s: {"n": spacings.count(s),
                         "dice": float(np.mean([a["dice"] for a, b in zip(stats, spacings) if b == s]))}
            for s in sorted(set(spacings)) if spacings.count(s) >= 3}
        dice = np.array([s["dice"] for s in stats])
        report[name]["n_below_0.6"] = int((dice < 0.6).sum())
        if len(stats) > 2:
            ml = np.array([s["target_ml"] for s in stats])
            report[name]["corr_dice_target_volume"] = float(np.corrcoef(dice, ml)[0, 1])
        low = sorted(stats, key=lambda s: s["dice"])[:5]
        report[name]["lowest_five"] = FA.aggregate(low)
        private[name] = [dict(s, case=c) for s, c in zip(stats, parts[name])]
    losses = [float(v) for _, v in log]
    step = max(1, len(losses) // 10)
    report["loss_curve"] = [round(float(np.mean(losses[i:i + step])), 4) for i in range(0, len(losses), step)]
    report["arm"] = arm
    report["version"] = FA.FAILURE_ANALYSIS_VERSION
    write_private_json(out_path, {"aggregate": report, "cases": private, "time": now(),
                                  "code_head": git_head(os.path.dirname(os.path.dirname(HERE)))})
    print("ANALYSIS:", json.dumps(_rounded(report)))


def _rounded(o):
    if isinstance(o, dict):
        return {k: _rounded(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_rounded(v) for v in o]
    return round(o, 3) if isinstance(o, float) else o


def cmd_overlays(args):
    """QC overlays for every development scan (plan 4.9). They show real MRI: they stay on the device."""
    from PIL import Image
    from bowelnca import failure_analysis as FA
    parts = load_partitions(args.partitions)["partitions"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    n = 0
    for name in ("selection30", "train20"):
        out = os.path.join(run_dir, "overlays", name)
        os.makedirs(out, mode=0o700, exist_ok=True)
        for item in load_set(args, parts[name]):
            pred = np.load(os.path.join(run_dir, "predictions", item["case"] + ".npz"))["pred"]
            m = FA.overlay_montage(item["image"], item["label"] > 0, pred)
            path = os.path.join(out, item["case"] + ".png")
            Image.fromarray(m).save(path)
            os.chmod(path, 0o600)
            n += 1
    print("OVERLAYS:", n, "written (reference green, prediction red, agreement yellow)")


def cmd_axes(args):
    """Find the body axes from organ positions; the headers do not match the published coronal protocol."""
    from bowelnca import failure_analysis as FA
    cents, header, named, spacings = [], {}, {}, []
    for case in load_partitions(args.partitions)["partitions"]["development50"]:
        import nibabel as nib
        path = case_paths(args, case)[1]
        hdr = nib.load(path).header
        key = "qform=%d sform=%d" % (int(hdr["qform_code"]), int(hdr["sform_code"]))
        header[key] = header.get(key, 0) + 1
        lab, aff = load_canonical(path, True)
        thick = PP.thick_axis(aff)
        order = [k for k in range(3) if k != thick] + [thick]           # the stored order of preprocess
        lab, sp = np.transpose(lab, order), np.linalg.norm(aff[:3, :3], axis=0)[order]
        named["".join("RAS"[k] for k in order)] = named.get("".join("RAS"[k] for k in order), 0) + 1
        spacings.append(sp)
        cents.append(FA.label_centroids(lab, sp))
    axes = FA.infer_axes(cents)
    out = os.path.join(args.work, "axes.json")
    if not os.path.exists(out):
        write_private_json(out, axes)
    print("HEADER_CODES:", header, "SPACING_MEDIAN:", [round(float(v), 3) for v in np.median(spacings, axis=0)])
    print("HEADER_AXES:", named)
    if len(named) != 1:
        sys.exit("refused: the stored axis order differs between cases")
    print("BODY_AXES:", json.dumps(_rounded(axes)))


def load_axes(args):
    path = os.path.join(args.work, "axes.json")
    if not os.path.exists(path):
        sys.exit("refused: run the axes command first")
    with open(path) as f:
        return json.load(f)


def load_prediction(run_dir, item):
    return np.load(os.path.join(run_dir, "predictions", item["case"] + ".npz"))["pred"]


def cmd_regions(args):
    """Dice, precision and recall by body region, from the masks stored by analyze (model grid)."""
    from bowelnca import failure_analysis as FA
    axes, parts = load_axes(args), load_partitions(args.partitions)["partitions"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    report = {"grid": "model"}
    for name in ("selection30", "train20"):
        rows = []
        for item in load_set(args, parts[name]):
            pred, ref = load_prediction(run_dir, item), item["label"] > 0
            both = int(pred.sum()) + int(ref.sum())
            rows.append((2.0 * int((pred & ref).sum()) / both, FA.region_stats(pred, ref, axes)))
        rows.sort(key=lambda r: r[0])
        report[name] = FA.aggregate_regions([r for _, r in rows])
        report[name + "_lowest_five"] = FA.aggregate_regions([r for _, r in rows[:5]])
    print("REGIONS:", json.dumps(_rounded(report)))


def cmd_compare(args):
    """Paired per-case differences on Selection30: Dice (original grid) and Dice by front-to-back third."""
    from bowelnca import failure_analysis as FA
    axes, cases = load_axes(args), load_partitions(args.partitions)["partitions"]["selection30"]
    if not args.baseline or args.baseline == args.run_id:
        sys.exit("refused: name another run with --baseline")
    dice, thirds = [], []
    for run in (args.run_id, args.baseline):
        run_dir = os.path.join(args.work, "runs", run)
        with open(os.path.join(run_dir, "eval-selection30.json")) as f:
            rows = {c["case"]: c["dice"] for c in json.load(f)["cases"]}
        if sorted(rows) != sorted(cases):
            sys.exit("refused: a run was not evaluated on exactly the Selection30 cases")
        dice.append([rows[c] for c in cases])
        thirds.append([FA.region_stats(load_prediction(run_dir, item), item["label"] > 0, axes)
                       for item in load_set(args, cases)])
    report = {"run": args.run_id, "baseline": args.baseline, "dice": FA.paired_difference(*dice)}
    for region in FA.REGIONS["anterior"]:
        key = "anterior:" + region
        pairs = [(a[key]["dice"], b[key]["dice"]) for a, b in zip(*thirds)]
        pairs = [p for p in pairs if None not in p]
        report[key] = dict(FA.paired_difference(*zip(*pairs)), run_mean=float(np.mean([a for a, _ in pairs])),
                           baseline_mean=float(np.mean([b for _, b in pairs])))
    print("COMPARE:", json.dumps(_rounded(report)))


def cmd_brightness(args):
    """Recall on dark and bright bowel (Selection30, model grid), alone or paired with --baseline.

    Brightness always comes from the stored image without CLAHE, so both runs are split at the same voxels. The
    limit between dark and bright is the median target voxel of train20, which no Selection30 case influences."""
    from bowelnca import failure_analysis as FA
    parts = load_partitions(args.partitions)["partitions"]
    limit = float(np.median(np.concatenate([i["image"][i["label"] > 0] for i in load_set(args, parts["train20"])])))
    n4 = 0
    for case in parts["development50"]:
        with np.load(os.path.join(args.work, "derived", case + ".npz")) as z:
            n4 += json.loads(str(z["history"])).get("n4") is not None
    report = {"n4_applied": "%d of %d" % (n4, len(parts["development50"])), "dark_below": limit}
    runs = [args.run_id] + ([args.baseline] if args.baseline else [])
    stats = {run: [] for run in runs}
    for case in parts["selection30"]:
        item = load_set(args, [case])[0]
        with np.load(os.path.join(args.work, "derived", case + ".npz")) as z:
            body = z["body"] > 0
        for run in runs:
            pred = load_prediction(os.path.join(args.work, "runs", run), item)
            stats[run].append(FA.brightness_stats(item["image"], item["label"] > 0, pred, body, limit))
    for run in runs:
        report[run] = FA.brightness_summary(stats[run])
    if args.baseline:
        for key in ("recall_dark", "recall_bright"):
            pairs = [(a[key], b[key]) for a, b in zip(*(stats[r] for r in runs)) if None not in (a[key], b[key])]
            report["paired_" + key] = FA.paired_difference(*zip(*pairs))
    print("BRIGHTNESS:", json.dumps(_rounded(report)))


def cmd_review(args):
    """Review PDF for the scientific lead: the five lowest (or --highest) Selection30 cases, then --extra-cases.

    Shows real MRI and case numbers: private, never for Git, chat or CI."""
    import io
    from PIL import Image, ImageDraw, ImageFont
    from bowelnca import failure_analysis as FA
    axes, parts = load_axes(args), load_partitions(args.partitions)["partitions"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    with open(os.path.join(run_dir, "failure-analysis.json")) as f:
        scored = json.load(f)["cases"]
    dice = {c["case"]: c["dice"] for rows in scored.values() for c in rows}
    low = [c["case"] for c in sorted(scored["selection30"], key=lambda c: c["dice"], reverse=args.highest)[:5]]
    side = "highest" if args.highest else "lowest"
    extra = [c for c in (args.extra_cases or "").split(",") if c]
    if any(c not in parts["development50"] for c in extra):
        sys.exit("refused: a requested case is not a development case")
    try:
        font = ImageFont.load_default(size=30)
    except (TypeError, OSError, ImportError):
        font = ImageFont.load_default()
    chosen = [(c, "%s %d of 5" % (side, i + 1)) for i, c in enumerate(low)]
    chosen += [(c, "requested") for c in extra if c not in low]
    pages = []
    for case, why in chosen:
        item = load_set(args, [case])[0]
        img, ref = FA.coronal_view(item["image"], axes), FA.coronal_view(item["label"] > 0, axes)
        pred = FA.coronal_view(load_prediction(run_dir, item), axes)
        keep = np.flatnonzero((ref | pred).any(axis=(1, 2)))
        group = "Selection30" if case in parts["selection30"] else "train20 (training case)"
        title = "Case %s | %s | %s | Dice %.3f" % (case, why, group, dice[case])
        for at in range(0, len(keep), 4):
            tiles = [FA.slice_pair(img[k], ref[k], pred[k]) for k in keep[at:at + 4]]
            h, w = tiles[0][0].shape[:2]
            page = Image.new("RGB", (4 * w + 50, 2 * (h + 50) + 100), (255, 255, 255))
            draw = ImageDraw.Draw(page)
            draw.text((20, 10), title, fill=(0, 0, 0), font=font)
            draw.text((20, 50), "Reference green, prediction red, both yellow. Superior up, patient right at image "
                      "left (from organ positions, not the header).", fill=(0, 0, 0), font=font)
            for j, (plain, over) in enumerate(tiles):
                x, y = (j % 2) * (2 * w + 30) + 10, 100 + (j // 2) * (h + 50)
                draw.text((x, y), "Slice %d of %d (1 = most anterior)" % (keep[at + j] + 1, img.shape[0]),
                          fill=(0, 0, 0), font=font)
                page.paste(Image.fromarray(plain), (x, y + 40))
                page.paste(Image.fromarray(over), (x + w + 5, y + 40))
            pages.append(page)
    limit = 10 if args.highest else 18                                 # MB; mail limits, sent with other files
    for quality in (88, 75, 60, 45):
        buf = io.BytesIO()
        pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:], resolution=200, quality=quality)
        if buf.tell() < limit * 2 ** 20:
            break
    path = os.path.join(run_dir, "review-highest.pdf" if args.highest else "review.pdf")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(buf.getvalue())
    print("REVIEW: %d cases, %d pages, %.1f MB" % (len(chosen), len(pages), buf.tell() / 2 ** 20))


def _views(args, item, pred, axes):
    from bowelnca import failure_analysis as FA
    return tuple(FA.coronal_view(v, axes) for v in (item["image"], item["label"] > 0, pred, item["valid"] > 0))


def cmd_slices(args):
    """Dice and recall by coronal slice for train20 and selection30, from the masks stored by analyze."""
    from bowelnca import failure_analysis as FA
    axes, parts = load_axes(args), load_partitions(args.partitions)["partitions"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    report = {"run": args.run_id, "bins": "slice 1 = most anterior"}
    for name in ("train20", "selection30"):
        counts, absolute, decile, from_back, light, depth, edge = [], [], [], [], [], [], []
        for item in load_set(args, parts[name]):
            img, ref, pred, valid = _views(args, item, load_prediction(run_dir, item), axes)
            c, k = FA.slice_counts(pred, ref), np.arange(len(ref))
            held = np.flatnonzero(c[:, 2])
            a, b = int(held[0]), int(held[-1])
            counts.append(c)
            absolute.append(k + 1)
            decile.append(np.clip((k - a) * 10 // (b - a + 1), 0, 9) + 1)
            from_back.append(b - k)
            real = np.flatnonzero(valid.any(axis=(1, 2)))
            depth.append(len(real))
            edge.append([a - int(real[0]), int(real[-1]) - b])
            light.append([float(img[j][ref[j]].mean()) if ref[j].any() else np.nan for j in k])
        prof = {"by_slice": FA.slice_profile(counts, absolute), "by_decile": FA.slice_profile(counts, decile),
                "by_slices_from_last": {b: v for b, v in FA.slice_profile(counts, from_back).items() if b < 10}}
        for b, v in prof["by_decile"].items():
            v["target_intensity"] = float(np.nanmean([np.nanmean(np.where(d == b, lt, np.nan))
                                                      for d, lt in zip(decile, light) if (d == b).any()]))
        prof["real_slices_min_median_max"] = [int(np.min(depth)), float(np.median(depth)), int(np.max(depth))]
        prof["empty_real_slices_before_and_after_target_median"] = np.median(edge, axis=0).tolist()
        report[name] = prof
    print("SLICES:", json.dumps(_rounded(report)))


def cmd_shift(args):
    """Is the back of the volume lost because of where it sits on the slice grid?

    Moves the image forward by 0 to 4 and by 8 slices, predicts, and moves the prediction back. Upstream's nearest
    downsampling reads slices 0, 4, 8, ... at its coarse levels: shifts 1 to 3 change which slices those are, while
    4 and 8 keep them and only move the back to grid positions where the training cases more often hold bowel.
    Scores the back third and the last five slices of the target."""
    from bowelnca import failure_analysis as FA
    axes, parts = load_axes(args), load_partitions(args.partitions)["partitions"]
    if axes["anterior"]["axis"] != 2 or axes["anterior"]["sign"] > 0:
        sys.exit("refused: the test assumes slices stored from front to back")
    run_dir = os.path.join(args.work, "runs", args.run_id)
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    arm, channels, clahe = run_config(run_dir)
    torch, dev, cfg, model, _ = setup(args, shape, arm, channels)
    model.load_state_dict(torch.load(os.path.join(run_dir, "final_ema.pt"), map_location=dev))
    model.eval()
    report = {"run": args.run_id}
    for name in ("train20", "selection30"):
        items, starts = load_set(args, parts[name], clahe=clahe), []
        for item in items:
            held = np.flatnonzero((item["label"] > 0).any(axis=(0, 1)))
            starts.append((int(np.linspace(held[0], held[-1] + 1, 4).round()[2]), int(held[-1]) - 4))
        # A shift is used only when no case loses a scored slice.
        rows = {s: [] for s in (0, 1, 2, 3, 4, 8) if s <= min(a for a, _ in starts)}
        for item, (start, last) in zip(items, starts):
            ref, last = item["label"] > 0, max(start, last)
            for s in rows:
                moved = dict(item)
                for key in ("image", "valid"):
                    moved[key] = np.zeros_like(item[key])
                    moved[key][..., :shape[2] - s] = item[key][..., s:]
                prob = predict(torch, dev, model, moved, arm)
                hit = prob > 0.5 if arm != "D" else np.argmax(prob, axis=0) == 1
                pred = np.zeros_like(ref)
                pred[..., s:] = hit[..., :shape[2] - s]
                p, r = pred[..., start:], ref[..., start:]
                tp = int((p & r).sum())
                end = int((pred[..., last:] & ref[..., last:]).sum()) / int(ref[..., last:].sum())
                rows[s].append((2.0 * tp / (int(p.sum()) + int(r.sum())), tp / int(r.sum()), end))
        report[name] = {key: {s: float(np.mean([v[i] for v in r])) for s, r in rows.items()}
                        for i, key in enumerate(("back_third_dice", "back_third_recall", "last_five_recall"))}
        print("SHIFT_PROGRESS:", name, flush=True)
    print("SHIFT:", json.dumps(_rounded(report)))


def cmd_isolated(args):
    """Isolated label 3 components in the development labels: private CSV and picture PDF. Edits nothing."""
    import csv
    from PIL import Image, ImageDraw, ImageFont
    from bowelnca import failure_analysis as FA
    axes, parts = load_axes(args), load_partitions(args.partitions)["partitions"]
    try:
        font = ImageFont.load_default(size=22)
    except (TypeError, OSError, ImportError):
        font = ImageFont.load_default()
    found, total_ml = [], 0.0
    for case in parts["development50"]:
        lab, aff = load_canonical(case_paths(args, case)[1], True)
        thick = PP.thick_axis(aff)
        order = [k for k in range(3) if k != thick] + [thick]
        ref = np.transpose(lab, order) == PP.TARGET_SOURCE_LABEL
        spacing = tuple(float(v) for v in np.linalg.norm(aff[:3, :3], axis=0)[order])
        z = np.load(os.path.join(args.work, "derived", case + ".npz"))
        offset = int(json.loads(str(z["history"]))["crop_start"][2])
        depth, flip = z["image"].shape[2], axes["anterior"]["sign"] > 0
        total_ml += float(ref.sum() * np.prod(spacing) / 1000.0)

        def number(k):                                   # native slice -> slice number of the review PDF
            k = k - offset
            return depth - k if flip else k + 1
        comp, items = FA.isolated_components(ref, spacing)
        for it in items:
            idx = np.argwhere(comp == it["label"])
            planes = np.unique(idx[:, 2])
            best = int(planes[np.argmax([(idx[:, 2] == p).sum() for p in planes])])
            nums = sorted(number(int(p)) for p in planes)
            found.append(dict(it, case=case, reason="isolated", first=nums[0], last=nums[-1], best=best,
                              shown=number(best), at=idx[idx[:, 2] == best].mean(axis=0)[:2], spacing=spacing,
                              mask=comp[..., best] == it["label"]))
        for k, a, b, c, d in FA.rectangles(np.moveaxis(ref, 2, 0)):
            m = np.zeros(ref.shape[:2], dtype=bool)
            m[a:b, c:d] = ref[a:b, c:d, k]
            hit = [f for f in found if f["case"] == case and f["best"] == k and (f["mask"] & m).any()]
            if hit:
                hit[0]["reason"] = "isolated, rectangle"
                continue
            found.append({"case": case, "reason": "rectangle", "voxels": int(m.sum()), "distance_mm": 0.0,
                          "ml": float(m.sum() * np.prod(spacing) / 1000.0), "first": number(k), "last": number(k),
                          "best": k, "shown": number(k), "at": np.array([(a + b - 1) / 2, (c + d - 1) / 2]),
                          "spacing": spacing, "mask": m})
    found.sort(key=lambda f: ("rectangle" not in f["reason"], -f["ml"]))   # rectangles first, so all are pictured
    group = {c: n for n in ("selection30", "train20") for c in parts[n]}
    path = os.path.join(args.work, "isolated-labels.csv")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "case", "set", "reason", "first_slice", "last_slice", "voxels", "volume_ml",
                    "distance_to_main_bowel_mm"])
        for i, it in enumerate(found, start=1):
            w.writerow([i, it["case"], group[it["case"]], it["reason"], it["first"], it["last"], it["voxels"],
                        "%.3f" % it["ml"], "%.1f" % it["distance_mm"]])
    tiles, side = [], 420
    for i, it in enumerate(found[:120], start=1):
        img, _ = load_canonical(case_paths(args, it["case"])[0], False)
        img = np.transpose(img, order_of(args, it["case"]))[..., it["best"]]
        lo, hi = np.percentile(img, [0.5, 99.5])
        plane = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)[..., None]
        view = [FA.coronal_view(v[..., None], axes)[0] for v in (plane[..., 0], it["mask"])]
        plain, over = FA.slice_pair(view[0], np.zeros_like(view[1], dtype=bool), view[1], scale=2)
        pair = np.concatenate([plain, over], axis=1)
        tile = Image.fromarray(pair).resize((2 * side, int(side * pair.shape[0] * 2 / pair.shape[1])))
        text = "No %d | case %s | slice %d | %.2f ml | %s" % (i, it["case"], it["shown"], it["ml"], it["reason"])
        if it["distance_mm"]:
            text += " | %.0f mm away" % it["distance_mm"]
        tiles.append((text, tile))
    pages = []
    for at in range(0, len(tiles), 6):
        part = tiles[at:at + 6]
        h = max(t.size[1] for _, t in part) + 40
        page = Image.new("RGB", (4 * side + 60, 3 * h + 60), (255, 255, 255))
        draw = ImageDraw.Draw(page)
        draw.text((20, 10), "Isolated or rectangular small-bowel labels (red outline). Slice numbers match the "
                  "review PDF. Masks unchanged.", fill=(0, 0, 0), font=font)
        for j, (text, tile) in enumerate(part):
            x, y = 20 + (j % 2) * (2 * side + 20), 50 + (j // 2) * h
            draw.text((x, y), text, fill=(0, 0, 0), font=font)
            page.paste(tile, (x, y + 32))
        pages.append(page)
    if pages:
        pdf = os.path.join(args.work, "isolated-labels.pdf")
        with os.fdopen(os.open(pdf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            pages[0].save(f, format="PDF", save_all=True, append_images=pages[1:], resolution=150, quality=80)
    iso = [f for f in found if f["reason"] != "rectangle"]
    ml = sum(f["ml"] for f in iso)
    asked = [int(c) for c in (args.extra_cases or "").split(",") if c]
    have = {int(f["case"]) for f in found} if asked else set()
    print("ISOLATED:", json.dumps(_rounded({
        "listed": len(found), "isolated": len(iso), "rectangles": sum("rectangle" in f["reason"] for f in found),
        "cases_with_any": len({f["case"] for f in found}), "isolated_ml_total": ml,
        "isolated_share_of_label": ml / total_ml, "isolated_over_1_ml": sum(f["ml"] > 1 for f in iso),
        "train20_cases": len({f["case"] for f in found} & set(parts["train20"])), "pictured": len(tiles),
        "requested_cases_listed": "%d of %d" % (sum(c in have for c in asked), len(asked))})))


def order_of(args, case):
    """Stored axis order (in-plane, in-plane, slice) of a canonical volume."""
    import nibabel as nib
    thick = PP.thick_axis(nib.load(case_paths(args, case)[1]).affine)
    return [k for k in range(3) if k != thick] + [thick]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["shape", "preprocess", "probe", "train", "evaluate", "analyze",
                                        "overlays", "axes", "regions", "review", "context",
                                        "slices", "shift", "isolated", "compare", "brightness"])
    ap.add_argument("--data", default="/data/bowelnca/datasets/dev-1")
    ap.add_argument("--partitions", default="/data/bowelnca/datasets/partitions/dev_partitions.json")
    ap.add_argument("--work", required=True, help="private work directory (derived data, runs)")
    ap.add_argument("--upstream", required=True, help="OctreeNCA checkout at the pinned commit")
    ap.add_argument("--image-pattern", default="{case}_data.nii.gz")
    ap.add_argument("--label-pattern", default="{case}_label.nii.gz")
    ap.add_argument("--batch-size", type=int, default=AA.UPSTREAM_DEFAULTS["batch_size"])
    ap.add_argument("--patch-inplane", type=int, default=AA.UPSTREAM_DEFAULTS["patch_inplane"])
    ap.add_argument("--patch-z", type=int, default=AA.UPSTREAM_DEFAULTS["patch_z"])
    ap.add_argument("--steps", type=int, default=20, help="probe steps")
    ap.add_argument("--workers", type=int, default=4, help="augmentation threads")
    ap.add_argument("--budget-hours", type=float, default=20.0)
    ap.add_argument("--epochs", type=int, default=AA.UPSTREAM_DEFAULTS["n_epochs"])
    ap.add_argument("--max-hours", type=float, default=20.0, help="hard wall-clock stop for train (resumable)")
    ap.add_argument("--checkpoint-every", type=int, default=25)
    ap.add_argument("--partition", default=None)
    ap.add_argument("--arm", choices=sorted(AA.ARMS), default="A", help="probe and train; later steps read run.json")
    ap.add_argument("--slice-shift", type=int, default=0,
                    help="probe and train: random shift of up to this many whole slices (D36 fixes 3)")
    ap.add_argument("--clahe", action="store_true", help="probe and train: the fixed in-plane contrast step (D37)")
    ap.add_argument("--channels", type=int, default=AA.UPSTREAM_DEFAULTS["channel_n"],
                    help="probe and train: total channels (D38 uses 19 for Arm D)")
    ap.add_argument("--baseline", default=None, help="compare and brightness: the run to subtract")
    ap.add_argument("--run-id", default=None, help="default: arm<ARM>-train20-s42")
    ap.add_argument("--extra-cases", default=None, help="review: comma-separated development cases to append")
    ap.add_argument("--highest", action="store_true", help="review: the five highest cases instead")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    if args.max_hours > 24 or args.budget_hours > 24:
        sys.exit("refused: work above 24 hours needs the scientific lead's explicit permission")
    if args.workers < 1 or args.steps < 4:
        sys.exit("refused: --workers must be at least 1 and --steps at least 4")
    if not 0 <= args.slice_shift <= 4:
        sys.exit("refused: --slice-shift must be between 0 and 4")
    if args.partition is None:
        args.partition = "train20" if args.command == "train" else "selection30"
    if args.run_id is None:
        args.run_id = "arm%s-train20-s42" % args.arm
    if args.command == "train" and args.partition not in ("train20", "train30", "train40"):
        sys.exit("refused: training partitions are train20, train30 or train40")
    {"shape": cmd_shape, "preprocess": cmd_preprocess, "probe": cmd_probe, "train": cmd_train,
     "evaluate": cmd_evaluate, "analyze": cmd_analyze, "overlays": cmd_overlays,
     "axes": cmd_axes, "regions": cmd_regions, "review": cmd_review,
     "context": cmd_context,
     "slices": cmd_slices, "shift": cmd_shift, "isolated": cmd_isolated, "compare": cmd_compare,
     "brightness": cmd_brightness}[args.command](args)


if __name__ == "__main__":
    main()
