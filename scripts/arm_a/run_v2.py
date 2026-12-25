#!/usr/bin/env python3
"""Training runner for the v2 phase (D39): the two-way NCA ("v2") and the compact U-Net yardstick ("unet").

  probe     time --iterations training steps and one prediction; needed once per network and precision
  plan      choose the precision from the stored probes and say how many iterations fit the full run
  train     the full run on train20 with the pilot's augmentation and slice shift; resumable
  twoscan   can the network learn two training scans? v2, or v1 (Arm A) as the reference

Evaluation and analysis stay in run_arm_a.py (``evaluate``, ``analyze``, ``regions``, ``slices``, ``shift``,
``compare``), which reads the network from the run's own record. Stdout carries aggregate lines only; case numbers
go to private files under --work. Only development cases are read.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import run_arm_a as RA  # noqa: E402  (also puts src/ on the path)
import numpy as np  # noqa: E402

from bowelnca import arm_a as AA  # noqa: E402
from bowelnca import nets_v2 as N2  # noqa: E402

FULL_RUN_HOURS = 72.0          # D39: limit for the runs of this phase, instead of 24 hours
MIN_ITERATIONS = 20_000        # D39: with fewer, the scientific lead is told before the full run starts
MARGIN = 0.95                  # share of the wall clock planned for iterations; the rest covers checkpoints
TWO_SCAN_PASS = 0.95
SLICE_SHIFT = 3                # D36
WEIGHT_DECAY, CLIP = 1e-5, 1.0
LOG_EVERY = 20


def draw(net, item, k, augment):
    """Training sample number ``k``: arrays as (slice, in-plane, in-plane), real slices and patch corner."""
    rng = np.random.default_rng([RA.SEED, 2, k])
    img, lab, real = item["image"], item["label"], item["valid"].any(axis=(0, 1))
    if augment:
        img, lab, real = RA.augmented(item, int(rng.integers(0, 2 ** 63 - 1)), SLICE_SHIFT)
    corner = N2.patch_corner(rng, lab, N2.PATCH[net], centred=k % 2 == 0)      # exactly half on bowel
    if net == "unet":
        at = tuple(slice(c, c + p) for c, p in zip(corner, N2.PATCH[net]))
        img, lab = img[at], lab[at]
    return (np.ascontiguousarray(np.moveaxis(img, 2, 0), dtype=np.float32),
            np.ascontiguousarray(np.moveaxis(lab, 2, 0) > 0, dtype=np.float32), real, corner)


def batches(pool, net, data, start, stop, augment, ahead=4):
    """Batches of iterations ``start`` to ``stop - 1``, prepared early on threads. Every sample depends only on its
    number, so a resumed run continues with the samples it would have had."""
    size, n, queue = N2.BATCH[net], len(data), []
    for i in range(start, stop):
        jobs = []
        for k in range(i * size, (i + 1) * size):
            order = np.random.default_rng([RA.SEED, 1, k // n]).permutation(n)
            jobs.append(pool.submit(draw, net, data[order[k % n]], k, augment))
        queue.append(jobs)
        if len(queue) > ahead:
            yield [f.result() for f in queue.pop(0)]
    for jobs in queue:
        yield [f.result() for f in jobs]


def fit(args, net, data, iterations, precision, augment, run_dir=None, max_hours=FULL_RUN_HOURS, check=None,
        check_every=None):
    """Train; returns ``(torch, dev, averaged model, info)``. ``check(model)`` returning True ends the run early."""
    torch, dev, _, model, _ = RA.setup(args, None, net)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    ema = AA.EMA(model, N2.ema_decay(iterations))
    scaler = torch.cuda.amp.GradScaler(enabled=precision == "mixed" and dev == "cuda")
    ckpt = os.path.join(run_dir, "checkpoint.pt") if run_dir else None
    start, log = 0, []
    if ckpt and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"])
        ema.model.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start, log = st["iteration"], st["log"]
        print("RESUMED_AT_ITERATION:", start, flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    pool, t0, saved, recent = ThreadPoolExecutor(args.workers), time.time(), time.time(), []
    done, passed, warm, t_warm = start, False, start + max(1, min(20, (iterations - start) // 4)), None
    model.train()
    for i, batch in zip(range(start, iterations), batches(pool, net, data, start, iterations, augment)):
        torch.manual_seed(RA.SEED + i)                          # the random cell updates; same after a resume
        for group in opt.param_groups:
            group["lr"] = N2.learning_rate(i, iterations)
        x, y, real = (torch.from_numpy(np.stack([b[j] for b in batch])).to(dev) for j in range(3))
        corner = batch[0][3] if net == "v2" else None
        opt.zero_grad(set_to_none=True)
        with N2.autocast(dev, precision):
            logits = model.net(x[:, None], corner) if net == "v2" else model.net(x[:, None])
        loss = N2.level_loss(logits, y[:, None], real, corner)
        value = float(loss.detach())
        if not np.isfinite(value):
            sys.exit("refused: non-finite loss at iteration %d" % (i + 1))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        done = i + 1
        recent.append(value)
        if done == warm:
            if dev == "cuda":
                torch.cuda.synchronize()
            t_warm = time.time()
        if done % LOG_EVERY == 0 or done == iterations:
            log.append([done, float(np.mean(recent))])
            recent = []
        hours = (time.time() - t0) / 3600
        late = hours > max_hours
        if ckpt and (time.time() - saved > args.checkpoint_minutes * 60 or late or done == iterations):
            torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "iteration": done, "log": log}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            saved = time.time()
            print("ITERATION: %d/%d loss %.4f elapsed_h %.2f peak_gib %s" % (
                done, iterations, log[-1][1] if log else value, hours, peak_gib(torch, dev)), flush=True)
        if check and (done % check_every == 0 or done == iterations or late):
            passed = bool(check(torch, dev, ema.model, done, hours))
        if passed or late:
            break
    if dev == "cuda":
        torch.cuda.synchronize()
    pace = (time.time() - t_warm) / (done - warm) if t_warm and done > warm else None
    pool.shutdown()
    return torch, dev, ema.model, {"iterations_done": done, "iterations": iterations, "passed": passed, "log": log,
                                   "hours": (time.time() - t0) / 3600, "seconds_per_iteration": pace,
                                   "peak_gib": peak_gib(torch, dev)}


def peak_gib(torch, dev):
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else None


def probe_path(args, net, precision):
    return os.path.join(args.work, "probe-%s-%s.json" % (net, precision))


def cmd_probe(args):
    path = probe_path(args, args.net, args.precision)
    if os.path.exists(path):
        os.remove(path)                                         # this probe's own earlier record
    data = RA.load_set(args, RA.load_partitions(args.partitions)["partitions"]["train20"])
    try:
        torch, dev, model, info = fit(args, args.net, data, args.iterations, args.precision, True)
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model.eval()
        t = time.time()
        RA.predict(torch, dev, model, data[0], args.net)
        rec = {"net": args.net, "precision": args.precision, "iterations": args.iterations,
               "seconds_per_iteration": info["seconds_per_iteration"], "peak_gib_training": info["peak_gib"],
               "inference_seconds": time.time() - t, "peak_gib_inference": peak_gib(torch, dev),
               "loss_first": info["log"][0][1], "loss_last": info["log"][-1][1],
               "fit_in_full_run": int(FULL_RUN_HOURS * MARGIN * 3600 // info["seconds_per_iteration"]),
               "parameters": sum(p.numel() for p in model.parameters()), "time": RA.now(),
               "environment": RA.environment(torch, dev), "code_head": RA.git_head(HERE)}
    except RuntimeError as e:
        if "out of memory" not in str(e) and "NvMap" not in str(e):
            raise
        sys.exit("PROBE_FAILED: %s in %s precision does not fit in memory" % (args.net, args.precision))
    RA.write_private_json(path, rec)
    print("PROBE:", json.dumps({k: v for k, v in RA._rounded(rec).items() if k not in ("environment", "code_head")}))


def choose(args, net):
    """Full precision when the full run then has enough iterations, otherwise mixed (rule fixed in D39)."""
    found = {}
    for precision in ("full", "mixed"):
        if os.path.exists(probe_path(args, net, precision)):
            with open(probe_path(args, net, precision)) as f:
                found[precision] = json.load(f)
    if not found:
        sys.exit("refused: no usable probe for %s" % net)
    if "mixed" not in found or found.get("full", {}).get("fit_in_full_run", 0) >= MIN_ITERATIONS:
        return "full", found["full"]
    return "mixed", found["mixed"]


def cmd_plan(args):
    precision, rec = choose(args, args.net)
    print("PLAN:", json.dumps({"net": args.net, "precision": precision, "full_run_iterations": rec["fit_in_full_run"],
                               "enough": rec["fit_in_full_run"] >= MIN_ITERATIONS, "needed": MIN_ITERATIONS}))


def start_record(args, run_dir, net, n_train, **extra):
    """Write ``run.json``, or check that a resumed run keeps its settings."""
    path = os.path.join(run_dir, "run.json")
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old["arm"] != net or any(old.get(k) != v for k, v in extra.items()):
            sys.exit("refused: this run was started with other settings")
        return
    parts = RA.load_partitions(args.partitions)
    record = {"run_id": args.run_id, "arm": net, "started": RA.now(), "n_train": n_train, "seed": RA.SEED,
              "partitions_sha256": RA.sha256_file(args.partitions),
              "split_manifest_sha256": parts.get("split_manifest_sha256"), "preprocess": RA.PP.PREPROCESS_VERSION,
              "code_head": RA.git_head(HERE), "code_clean": RA.git_clean(HERE), "workers": args.workers}
    if net in N2.NETS:
        record.update({"nets_v2": N2.NETS_V2_VERSION, "patch": list(N2.PATCH[net]), "batch_size": N2.BATCH[net],
                       "optimizer": {"name": "AdamW", "lr": [1e-3, 1e-5], "schedule": "cosine",
                                     "weight_decay": WEIGHT_DECAY, "clip": CLIP},
                       "ema_decay_per_iteration": N2.ema_decay(extra["iterations"]),
                       "loss": "Dice + BCE per level, padded slices left out", "level_weights": N2.LEVEL_WEIGHTS})
    os.makedirs(run_dir, mode=0o700, exist_ok=False)
    RA.write_private_json(path, dict(record, **extra))


def cmd_train(args):
    if args.net not in N2.NETS or not args.run_id or not args.iterations:
        sys.exit("refused: train needs --net v2 or unet, --run-id and --iterations")
    cases = RA.load_partitions(args.partitions)["partitions"]["train20"]
    run_dir = os.path.join(args.work, "runs", args.run_id)
    if os.path.exists(os.path.join(run_dir, "final_ema.pt")):
        sys.exit("refused: this run is already finished")
    start_record(args, run_dir, args.net, len(cases), partition="train20", iterations=args.iterations,
                 precision=args.precision, slice_shift=SLICE_SHIFT,
                 augmentation={k: list(v) if isinstance(v, tuple) else v for k, v in AA.AUGMENTATION.items()})
    torch, dev, model, info = fit(args, args.net, RA.load_set(args, cases), args.iterations, args.precision, True,
                                  run_dir, args.max_hours)
    if info["iterations_done"] < args.iterations:
        print("STOPPED_AT_WALL_CLOCK_LIMIT: iteration", info["iterations_done"], "(resume with the same command)")
        sys.exit(3)
    torch.save(model.state_dict(), os.path.join(run_dir, "final_ema.pt"))
    print("TRAINED: %d iterations, %.1f h, final loss %.4f, peak %s GiB" % (
        args.iterations, info["hours"], info["log"][-1][1], info["peak_gib"]))


def two_scans(args):
    """The lowest-numbered train20 case of each of the two in-plane spacing groups, fixed without looking at it."""
    first = {}
    for case in sorted(RA.load_partitions(args.partitions)["partitions"]["train20"], key=lambda c: (len(c), c)):
        with np.load(os.path.join(args.work, "derived", case + ".npz")) as z:
            spacing = json.loads(str(z["history"]))["original_spacing_mm"]
        first.setdefault(round(min(spacing), 2), []).append(case)
    groups = sorted(first.values(), key=len, reverse=True)[:2]
    if len(groups) < 2:
        sys.exit("refused: train20 holds one in-plane spacing only")
    return [g[0] for g in groups]


def cmd_twoscan(args):
    """No augmentation, at most --max-hours, Dice on the same two scans on the 1.25 mm grid."""
    cases = two_scans(args)
    items = RA.load_set(args, cases)
    run_dir, curve = os.path.join(args.work, "runs", args.run_id or "twoscan-" + args.net), []
    if os.path.exists(run_dir):
        sys.exit("refused: this test already has a run directory")

    def check(torch, dev, model, done, hours):
        model.eval()
        dice = []
        for item in items:
            pred, ref = RA.predict(torch, dev, model, item, "A") > 0.5, item["label"] > 0
            dice.append(2.0 * int((pred & ref).sum()) / (int(pred.sum()) + int(ref.sum())))
        curve.append([done, round(hours, 3)] + [round(d, 4) for d in dice])
        print("TWOSCAN_PROGRESS: %s step %d, %.2f h, Dice %.3f and %.3f" % (args.net, done, hours, *dice), flush=True)
        return min(dice) >= TWO_SCAN_PASS

    if args.net == "v1":
        torch, model, info = fit_v1(args, items, check, run_dir, cases)
    else:
        precision, rec = choose(args, args.net)
        iterations = int(0.9 * args.max_hours * 3600 // rec["seconds_per_iteration"])
        if args.iterations:
            iterations = min(iterations, args.iterations)
        start_record(args, run_dir, args.net, len(cases), cases=cases, iterations=iterations, precision=precision,
                     augmentation=None, slice_shift=0)
        torch, _, model, info = fit(args, args.net, items, iterations, precision, False, run_dir, args.max_hours,
                                    check, max(1, math.ceil(iterations / 10)))
        info["precision"] = precision
    torch.save(model.state_dict(), os.path.join(run_dir, "final_ema.pt"))
    RA.write_private_json(os.path.join(run_dir, "twoscan.json"), dict(info, cases=cases, curve=curve))
    print("TWOSCAN:", json.dumps({"net": args.net, "passed": info["passed"], "dice": curve[-1][2:],
                                  "steps": info["iterations_done"], "planned_steps": info["iterations"],
                                  "step_unit": "epoch" if args.net == "v1" else "iteration",
                                  "hours": round(info["hours"], 2), "peak_gib": info["peak_gib"],
                                  "precision": info.get("precision", "full")}))


def fit_v1(args, items, check, run_dir, cases):
    """Arm A with its own recipe. The two scans fill the 20 places of train20, so an epoch keeps its 7 steps and
    the learning rate and weight averaging follow the schedule of the reference run."""
    with open(os.path.join(args.work, "model_shape.json")) as f:
        shape = tuple(json.load(f)["model_shape"])
    torch, dev, cfg, model, loss_f = RA.setup(args, shape)
    d, epochs = AA.UPSTREAM_DEFAULTS, args.iterations or AA.UPSTREAM_DEFAULTS["n_epochs"]
    start_record(args, run_dir, "A", len(cases), cases=cases, epochs=epochs, model_config=cfg, augmentation=None,
                 slice_shift=0, upstream_head=RA.git_head(args.upstream))
    opt = torch.optim.Adam(model.parameters(), lr=d["lr"], betas=d["betas"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=d["lr_gamma_per_epoch"])
    ema, rng, t0, log = AA.EMA(model, d["ema_decay"]), np.random.default_rng(RA.SEED), time.time(), []
    places = [(i["image"], i["label"], i["valid"].any(axis=(0, 1))) for i in items] * 10
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        model.train()
        order, losses = rng.permutation(len(places)), []
        for at in range(0, len(places), d["batch_size"]):
            x, y = RA.to_tensors(torch, dev, [places[j] for j in order[at:at + d["batch_size"]]], "A", True)
            opt.zero_grad()
            loss, _ = AA.loss_without_padding(loss_f, model(x, y, 1))
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if not np.isfinite(losses).all():
            sys.exit("refused: non-finite loss in epoch %d" % epoch)
        sched.step()
        ema.update(model)
        log.append([epoch, float(np.mean(losses))])
        hours = (time.time() - t0) / 3600
        late, passed = hours > args.max_hours, False
        if epoch % max(1, epochs // 10) == 0 or late:
            passed = check(torch, dev, ema.model, epoch, hours)
        if late or passed:
            break
    return torch, ema.model, {"iterations_done": epoch, "iterations": epochs, "passed": passed, "log": log,
                              "hours": (time.time() - t0) / 3600, "peak_gib": peak_gib(torch, dev)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["probe", "plan", "train", "twoscan"])
    ap.add_argument("--net", choices=["v2", "unet", "v1"], default="v2")
    ap.add_argument("--partitions", default="/data/bowelnca/datasets/partitions/dev_partitions.json")
    ap.add_argument("--work", required=True, help="private work directory (derived data, runs)")
    ap.add_argument("--upstream", required=True, help="OctreeNCA checkout at the pinned commit (v1 only)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--iterations", type=int, default=None, help="steps (epochs for v1); probe default 100")
    ap.add_argument("--precision", choices=["full", "mixed"], default="full", help="probe and train")
    ap.add_argument("--max-hours", type=float, default=None, help="wall-clock stop; default 72, two-scan test 6")
    ap.add_argument("--checkpoint-minutes", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4, help="augmentation threads")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    args.patch_inplane, args.patch_z = AA.UPSTREAM_DEFAULTS["patch_inplane"], AA.UPSTREAM_DEFAULTS["patch_z"]
    if args.max_hours is None:
        args.max_hours = 6.0 if args.command == "twoscan" else FULL_RUN_HOURS
    if args.max_hours > FULL_RUN_HOURS:
        sys.exit("refused: D39 allows at most 72 hours")
    if args.net == "v1" and args.command != "twoscan":
        sys.exit("refused: v1 is trained by run_arm_a.py; here it is only the two-scan reference")
    if args.command == "probe" and args.iterations is None:
        args.iterations = 100
    {"probe": cmd_probe, "plan": cmd_plan, "train": cmd_train, "twoscan": cmd_twoscan}[args.command](args)


if __name__ == "__main__":
    main()
