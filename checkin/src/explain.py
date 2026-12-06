"""F11 (could): Grad-CAM for ResNet-50 and last-layer CLS attention for ViT-Small on 4 validation galaxies."""
import numpy as np
import torch

import plotstyle as ps
from common import CLASS_NAMES, FIG, PROC, RES, SEED, load_json
from deep import RUNS, build_model, gpu_transform

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402


def load(run):
    cfg = dict(RUNS[run])
    model, mean, std = build_model(cfg)
    ck = torch.load(RES / "ckpt" / f"{run}_best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    return model.eval(), mean, std


def pick_examples():
    r = np.load(RES / "preds" / "resnet50_val.npz")
    v = np.load(RES / "preds" / "vit_small_val.npz")
    vp = dict(zip(v["idx"].tolist(), v["y_pred"].tolist()))
    rng = np.random.default_rng(SEED)
    out = []
    for c in (1, 0):  # Merging, Disturbed
        sel = r["y_true"] == c
        idx, pr = r["idx"][sel], r["y_pred"][sel]
        wrong = idx[(pr != c) | np.array([vp[i] != c for i in idx])]
        right = idx[(pr == c) & np.array([vp[i] == c for i in idx])]
        out.append(int(rng.choice(right)) if len(right) else int(rng.choice(idx)))
        out.append(int(rng.choice(wrong)) if len(wrong) else int(rng.choice(idx)))
    return out


def vit_cls_attention(model, x):
    blk = model.blocks[-1].attn
    if hasattr(blk, "fused_attn"):
        blk.fused_attn = False
    store = {}
    h = blk.attn_drop.register_forward_hook(lambda m, i, o: store.__setitem__("a", o.detach()))
    with torch.no_grad():
        logits = model(x)
    h.remove()
    a = store["a"]  # (B, heads, N, N)
    npref = getattr(model, "num_prefix_tokens", 1)
    cls = a[:, :, 0, npref:].mean(1)  # head-averaged CLS attention to patches
    g = int(round(cls.shape[-1] ** 0.5))
    cls = cls.reshape(-1, 1, g, g)
    cls = torch.nn.functional.interpolate(cls, size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
    cls = (cls - cls.amin((1, 2), keepdim=True)) / (cls.amax((1, 2), keepdim=True) - cls.amin((1, 2), keepdim=True) + 1e-8)
    return cls.numpy(), logits.argmax(1).numpy()


def main():
    from pytorch_grad_cam import GradCAM

    labels = np.load(PROC / "labels.npy")
    imgs = np.load(PROC / "images_u8.npy", mmap_mode="r")
    ex = pick_examples()
    xu8 = torch.from_numpy(np.stack([np.asarray(imgs[i]) for i in ex]))
    show = gpu_transform(xu8, False, [0, 0, 0], [1, 1, 1]).permute(0, 2, 3, 1).clamp(0, 1).numpy()

    rn, rm, rs = load("resnet50")
    xr = gpu_transform(xu8, False, rm, rs)
    with torch.no_grad():
        rpred = rn(xr).argmax(1).numpy()
    cam = GradCAM(model=rn, target_layers=[rn.layer4[-1]])
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    gc = cam(input_tensor=xr, targets=[ClassifierOutputTarget(int(p)) for p in rpred])

    vt, vm, vs = load("vit_small")
    att, vpred = vit_cls_attention(vt, gpu_transform(xu8, False, vm, vs))

    fig, axes = plt.subplots(4, 3, figsize=(6.6, 9.2))
    for k, i in enumerate(ex):
        t = CLASS_NAMES[labels[i]]
        axes[k, 0].imshow(show[k])
        axes[k, 0].set_title(f"#{i}  true: {t}", fontsize=7.5, loc="left")
        axes[k, 1].imshow(show[k])
        axes[k, 1].imshow(gc[k], cmap="inferno", alpha=0.45)
        ok = "" if rpred[k] == labels[i] else "  (wrong)"
        axes[k, 1].set_title(f"ResNet-50 Grad-CAM\npred: {CLASS_NAMES[rpred[k]]}{ok}", fontsize=7.5, loc="left")
        axes[k, 2].imshow(show[k])
        axes[k, 2].imshow(att[k], cmap="inferno", alpha=0.45)
        ok = "" if vpred[k] == labels[i] else "  (wrong)"
        axes[k, 2].set_title(f"ViT-Small CLS attention (last layer)\npred: {CLASS_NAMES[vpred[k]]}{ok}", fontsize=7.5,
                             loc="left")
        for a in axes[k]:
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
    fig.suptitle("Where the models look: 2 Merging + 2 Disturbed validation galaxies", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    ps.save(fig, FIG / "gradcam_examples.png")
    print("examples", ex, "resnet pred", rpred.tolist(), "vit pred", vpred.tolist(), "true", labels[ex].tolist())


if __name__ == "__main__":
    main()
