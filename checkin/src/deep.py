"""Step 7: deep models — timm pretrained CNN/ViT fine-tuning and a CNN trained from scratch.

Preemption-safe: a resumable "last" checkpoint is written after every epoch and picked up automatically
when SLURM requeues the job. Augmentation runs batched on the GPU (same ops as the plan's torchvision
pipeline: rotation +-180 deg with zero fill, h/v flips, antialiased resize to 224).
"""
import argparse
import csv
import math
import os
import socket
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from common import PROC, RES, SEED, eval_indices, load_json, load_splits, save_json, seed_everything

RUNS = {
    "resnet50": dict(arch="resnet50.a1_in1k", epochs=15, lr=3e-4, wd=0.05, warmup=1, batch=64, drop_path=0.0,
                     weighted=True),
    "vit_small": dict(arch="vit_small_patch16_224.augreg_in1k", epochs=15, lr=1e-4, wd=0.05, warmup=2, batch=64,
                      drop_path=0.1, weighted=True),
    "custom_cnn": dict(arch="custom_cnn", epochs=40, lr=1e-3, wd=1e-4, warmup=2, batch=128, drop_path=0.0,
                       weighted=True),
    "convnext_tiny": dict(arch="convnext_tiny.fb_in1k", epochs=15, lr=2e-4, wd=0.05, warmup=1, batch=64,
                          drop_path=0.1, weighted=True),
    "swin_tiny": dict(arch="swin_tiny_patch4_window7_224.ms_in1k", epochs=15, lr=1e-4, wd=0.05, warmup=2, batch=64,
                      drop_path=0.1, weighted=True),
    "resnet50_noweight": dict(arch="resnet50.a1_in1k", epochs=15, lr=3e-4, wd=0.05, warmup=1, batch=64,
                              drop_path=0.0, weighted=False),
}
FAMILY = {
    "custom_cnn": "scratch CNN",
    "resnet50": "pretrained CNN", "convnext_tiny": "pretrained CNN", "resnet50_noweight": "pretrained CNN",
    "vit_small": "pretrained transformer", "swin_tiny": "pretrained transformer",
}


class CustomCNN(nn.Module):
    """5 blocks (conv3x3-BN-ReLU)x2 + maxpool, channels 32..512, GAP, dropout 0.3, linear."""

    def __init__(self, n_classes=10, chans=(32, 64, 128, 256, 512), p_drop=0.3):
        super().__init__()
        layers, cin = [], 3
        for c in chans:
            layers += [nn.Conv2d(cin, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            cin = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p_drop)
        self.fc = nn.Linear(cin, n_classes)

    def forward(self, x):
        return self.fc(self.drop(self.pool(self.features(x)).flatten(1)))


def build_model(cfg):
    if cfg["arch"] == "custom_cnn":
        m = CustomCNN()
        st = load_json(PROC / "train_stats.json")
        return m, st["mean"], st["std"]
    import timm

    kw = dict(pretrained=True, num_classes=10)
    if cfg["drop_path"] > 0:
        kw["drop_path_rate"] = cfg["drop_path"]
    m = timm.create_model(cfg["arch"], **kw)
    # normalisation the weights were pretrained with (ImageNet mean/std, except 0.5/0.5 for the AugReg ViT)
    return m, list(m.pretrained_cfg["mean"]), list(m.pretrained_cfg["std"])


class NpyDataset(Dataset):
    def __init__(self, path, idx, labels):
        self.path, self.idx, self.labels, self.arr = str(path), np.asarray(idx), labels, None

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        j = int(self.idx[i])
        return torch.from_numpy(np.array(self.arr[j])), int(self.labels[j]), j  # copy: memmap is read-only


def gpu_transform(x_u8, train, mean, std, gen=None, size=224):
    """x_u8: (B,H,W,3) uint8 tensor on any device -> normalised (B,3,size,size) float."""
    x = x_u8.permute(0, 3, 1, 2).float().div_(255.0)
    B = x.shape[0]
    if train:
        dev = x.device
        ang = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * math.pi  # uniform in [-180, 180] deg
        c, s = torch.cos(ang), torch.sin(ang)
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1] = c, -s, s, c
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # fill=0
        hf = torch.rand(B, device=dev, generator=gen) < 0.5
        x = torch.where(hf[:, None, None, None], x.flip(3), x)
        vf = torch.rand(B, device=dev, generator=gen) < 0.5
        x = torch.where(vf[:, None, None, None], x.flip(2), x)
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    m = torch.as_tensor(mean, device=x.device, dtype=x.dtype)[None, :, None, None]
    sd = torch.as_tensor(std, device=x.device, dtype=x.dtype)[None, :, None, None]
    return (x - m) / sd


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def predict(model, loader, mean, std, channels_last):
    model.eval()
    L, Y, I = [], [], []
    for x, y, i in loader:
        x = gpu_transform(x.cuda(non_blocking=True), False, mean, std)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        L.append(out.float().cpu())
        Y.append(y)
        I.append(i)
    return torch.cat(L), torch.cat(Y), torch.cat(I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=list(RUNS))
    ap.add_argument("--overfit", type=int, default=0, help="sanity mode: train on N train images, no aug")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="override (used only for the overfit diagnostic)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--strict", action="store_true", help="overfit mode: exit 1 if the test fails")
    args = ap.parse_args()
    cfg = dict(RUNS[args.run])
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch"] = args.batch
    sanity = args.overfit > 0
    tag = (f"{args.run}_overfit" + (f"_bs{args.batch}" if args.batch else "") + (f"_ep{args.epochs}" if args.epochs and args.epochs != 30 else "")) if sanity else args.run
    seed_everything(SEED)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")

    labels = np.load(PROC / "labels.npy")
    tr_idx = np.asarray(load_splits()["train"])
    va_idx = eval_indices("val")  # the test split is never touched here
    if sanity:
        tr_idx = np.sort(np.random.default_rng(SEED).choice(tr_idx, args.overfit, replace=False))
        va_idx = tr_idx

    model, mean, std = build_model(cfg)
    channels_last = cfg["arch"].startswith(("resnet", "convnext", "custom"))
    model = model.to(dev)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())

    w = torch.tensor(load_json(PROC / "class_weights.json")["weights"], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=w.to(dev) if cfg["weighted"] else None)
    crit_cpu = nn.CrossEntropyLoss(weight=w if cfg["weighted"] else None)

    import timm.optim

    opt = timm.optim.create_optimizer_v2(model, opt="adamw", lr=cfg["lr"], weight_decay=cfg["wd"])
    imgs = PROC / "images_u8.npy"
    train_ds = NpyDataset(imgs, tr_idx, labels)
    eval_ds = NpyDataset(imgs, va_idx, labels)
    steps_per_epoch = len(train_ds) // cfg["batch"]  # drop_last
    total, warm = cfg["epochs"] * steps_per_epoch, cfg["warmup"] * steps_per_epoch

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    eval_loader = DataLoader(eval_ds, batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)

    ckdir = RES / "ckpt"
    ckdir.mkdir(parents=True, exist_ok=True)
    last_p, best_p = ckdir / f"{tag}_last.pt", ckdir / f"{tag}_best.pt"
    logdir = RES / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    state = {"epoch": 0, "best_f1": -1.0, "best_epoch": -1, "train_time_s": 0.0, "log": [], "restarts": 0}
    if last_p.exists() and not sanity:
        ck = torch.load(last_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        state["restarts"] += 1
        torch.set_rng_state(ck["rng_cpu"])
        torch.cuda.set_rng_state(ck["rng_cuda"])
        print(f"resumed from epoch {state['epoch']} (best f1 {state['best_f1']:.4f}, restart #{state['restarts']})")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"run={tag} arch={cfg['arch']} params={n_params / 1e6:.2f}M gpu={gpu_name} host={socket.gethostname()} "
          f"train={len(train_ds)} eval={len(eval_ds)} steps/epoch={steps_per_epoch} cfg={cfg} mean={mean} std={std}")

    gen = torch.Generator(device=dev)
    for epoch in range(state["epoch"], cfg["epochs"]):
        t0 = time.time()
        model.train()
        g = torch.Generator()
        g.manual_seed(SEED + epoch)
        gen.manual_seed(SEED * 1000 + epoch)
        loader = DataLoader(train_ds, batch_size=cfg["batch"], shuffle=True, generator=g, drop_last=True,
                            num_workers=args.workers, pin_memory=True)
        tl, tp, ty = 0.0, [], []
        for x, y, _ in loader:
            x = gpu_transform(x.cuda(non_blocking=True), not sanity, mean, std, gen=gen)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item()
            tp.append(out.argmax(1).cpu())
            ty.append(y.cpu())
        tp, ty = torch.cat(tp).numpy(), torch.cat(ty).numpy()
        logits, yv, _ = predict(model, eval_loader, mean, std, channels_last)
        vl = crit_cpu(logits, yv).item()
        pv = logits.argmax(1).numpy()
        yv = yv.numpy()
        row = {
            "epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "train_loss": tl / max(1, steps_per_epoch),
            "train_acc": float((tp == ty).mean()), "train_macro_f1": float(f1_score(ty, tp, average="macro")),
            "val_loss": vl, "val_acc": float((pv == yv).mean()),
            "val_macro_f1": float(f1_score(yv, pv, average="macro")), "epoch_time_s": time.time() - t0,
        }
        state["train_time_s"] += row["epoch_time_s"]
        state["log"].append(row)
        state["epoch"] = epoch + 1
        if row["val_macro_f1"] > state["best_f1"]:
            state["best_f1"], state["best_epoch"] = row["val_macro_f1"], epoch + 1
            if not sanity:
                atomic_save({"model": model.state_dict(), "epoch": epoch + 1, "val_macro_f1": row["val_macro_f1"],
                             "cfg": cfg}, best_p)
        if not sanity:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "state": state, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()},
                        last_p)
        with open(logdir / f"{tag}.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(state["log"])
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    info = {"run": tag, "arch": cfg["arch"], "family": FAMILY[args.run], "params": int(n_params), "gpu": gpu_name,
            "host": socket.gethostname(), "train_time_s": round(state["train_time_s"], 1),
            "epochs": cfg["epochs"], "best_epoch": state["best_epoch"], "best_val_macro_f1": state["best_f1"],
            "restarts": state["restarts"], "cfg": cfg, "norm_mean": mean, "norm_std": std,
            "torch": torch.__version__, "n_train": len(train_ds)}
    if sanity:
        logits, yv, _ = predict(model, eval_loader, mean, std, channels_last)
        acc = float((logits.argmax(1) == yv).float().mean())
        info.update({"overfit_n": args.overfit, "final_train_acc_eval_mode": acc,
                     "last_epoch_train_acc_running": state["log"][-1]["train_acc"], "passed": acc > 0.95})
        save_json(info, RES / "sanity" / f"{tag}.json")
        print(f"OVERFIT TEST {tag}: train acc (eval mode) = {acc:.4f} -> {'PASS' if acc > 0.95 else 'FAIL'}")
        if args.strict and acc <= 0.95:
            raise SystemExit(1)
        return
    # final predictions on the validation split with the best checkpoint
    model.load_state_dict(torch.load(best_p, map_location="cpu", weights_only=False)["model"])
    logits, yv, iv = predict(model, eval_loader, mean, std, channels_last)
    proba = logits.softmax(1).numpy()
    (RES / "preds").mkdir(parents=True, exist_ok=True)
    np.savez(RES / "preds" / f"{args.run}_val.npz", idx=iv.numpy(), y_true=yv.numpy(), proba=proba.astype(np.float32),
             y_pred=proba.argmax(1), logits=logits.numpy().astype(np.float32))
    info["val_macro_f1_best_ckpt"] = float(f1_score(yv.numpy(), proba.argmax(1), average="macro"))
    save_json(info, RES / "runs" / f"{args.run}.json")
    print("final", info)


if __name__ == "__main__":
    main()
