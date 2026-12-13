"""
CIFAR counterpart of the IG PATH-methods robustness benchmark: Blur IG, Guided IG, AGI.
=======================================================================================

This is to ExplanationPathMethodsRobustnessBenchmarkIG.py what
ExplanationCifarBaselineRobustnessBenchmarkIG.py is to the straight-line baseline files:
the SAME path methods and the SAME adaptive attack, but on CIFAR-10/100 with RobustBench
classifiers (32x32 images, small models, fast attacks) so it is light enough for a student
assignment. It reuses -- unchanged -- the path-method maps, the Ghorbani top-k adaptive
attack (full/BPDA), the similarity metrics and the plots from the ImageNet path file, and
the EXACT CIFAR model/data loading from the CIFAR baseline file. Only the model and data change.

Methods (--method)
    blur_ig    Blur Integrated Gradients (Xu, Venugopalan, Sundararajan, CVPR 2020). Differentiable
               FFT blur-path IG -> attacked FULLY ADAPTIVELY (the attack backprops through it).
    guided_ig  Guided Integrated Gradients (Kapishnikov et al., CVPR 2021). Non-differentiable adaptive
               path -> true forward map, straight-IG (BPDA) surrogate attack; robustness is a lower bound.
    agi        Adversarial Gradient Integration (Pan, Li, Zhu, IJCAI 2021). Baseline-free adversarial
               path over target classes; same surrogate-attack treatment as guided_ig.
               NOTE: the ImageNet AGI iterates 1000 target classes; here it iterates the dataset's
               actual classes (10 for CIFAR-10, 100 for CIFAR-100).

All maps use the SAME sum-to-1 reduction as the baselines, so every method is measured identically and
the numbers are directly comparable with the CIFAR baseline results (igcifar_*).

Why RobustBench: it ships both STANDARD and ADVERSARIALLY-TRAINED CIFAR models, so you can ask whether
the path method's robustness holds on a robust classifier the same way it does on a standard one.
RobustBench nets consume [0,1] and (if needed) normalise INTERNALLY, so IG lives in [0,1] pixel space
here and the model wrapper's `normalize` is the identity.

Prereqs (first time; on the server, via uv):
    uv add "git+https://github.com/RobustBench/robustbench.git" "setuptools<81"
Model weights download on first load (Google Drive); stage manually if your network blocks Drive
(see CifarRobustBenchInference.py / the setup guide).

Usage (one method per process, like the ImageNet suite):
    uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --model_name Standard --dataset cifar10 --method blur_ig   --max_images 200 --eps 0.5 1
    uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --model_name Standard --dataset cifar10 --method guided_ig --max_images 200 --eps 0.5 1
    uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --model_name Standard --dataset cifar10 --method agi       --max_images 200 --eps 0.5 1
    uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --collate   # ranks CIFAR baselines + path methods together

Results -> results/igcifarpath_<dataset>_<model_name>_<method>_img<N>/   (distinct from igcifar_*; nothing overwrites)
`--collate` here ranks the CIFAR straight-line baselines (igcifar_*) and the path methods (igcifarpath_*)
together, per model and eps, into results/igcifarall_RANKING.csv.

Example loop (standard classifier, all three path methods):
    for M in blur_ig guided_ig agi; do
      uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py \
        --model_name Standard --dataset cifar10 --method $M --max_images 200 --eps 0.5 1
    done
    uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --collate

export CUDA_VISIBLE_DEVICES=7
cd /data1/chethan/robustExAI
conda deactivate            
source .venv/bin/activate  
for M in blur_ig guided_ig agi; do
  uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py \
    --model_name Standard --dataset cifar10 --method $M --max_images 200 --eps 0.5 1 2 4
done

export CUDA_VISIBLE_DEVICES=6
cd /data1/chethan/robustExAI
conda deactivate            
source .venv/bin/activate  
for M in blur_ig guided_ig agi; do
  uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py \
    --model_name Carmon2019Unlabeled --dataset cifar10 --method $M --max_images 200 --eps 0.5 1 2 4
done

uv run python ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --collate

"""

import argparse
import csv
import glob
import importlib.util
import json
import os
import random as _random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
# Import the ImageNet PATH-methods file and reuse ITS BB instance: importing it monkeypatches that BB's
# ig_core / topk_attack / build_cache so blur_ig / guided_ig / agi dispatch correctly and the
# guided_ig / agi surrogate (BPDA) attack is in place. (Creating our own BB would NOT be patched.)
_spec = importlib.util.spec_from_file_location(
    "pathbench", os.path.join(HERE, "ExplanationPathMethodsRobustnessBenchmarkIG.py"))
PM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PM)
BB = PM.BB          # base-benchmark module patched with the path dispatch + surrogate attack
G = BB.G            # shared library (metrics, plots, beta helpers, set_seed)

PATH_METHODS = PM.PATH_METHODS                                   # ["blur_ig", "guided_ig", "agi"]
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR100_MEAN = [0.5071, 0.4865, 0.4409]
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


# --------------------------------------------------------------------------- #
# AGI for CIFAR: the ImageNet map hardcodes range(0, 999, ...) target classes, which is out of range
# for CIFAR's 10/100-way heads. Select targets from the dataset's actual classes instead. Everything
# else (the per-class adversarial search _agi_pgd, the reduction) is reused from the ImageNet file.
# ig_core_ext in the path module calls `_agi_map` as a module global, so patching PM._agi_map is enough.
# --------------------------------------------------------------------------- #
def _agi_map_cifar(model, x, class_idx, args):
    eps, max_iter = args.agi_eps, args.agi_iter
    num_classes = 100 if args.dataset == "cifar100" else 10
    init = int(class_idx.item())
    others = [c for c in range(num_classes) if c != init]
    k = min(args.agi_topk, len(others))
    stepc = max(1, len(others) // k)
    targets = others[::stepc][:k]
    step_grad = torch.zeros_like(x)
    with torch.enable_grad():
        for l in targets:
            step_grad = step_grad + PM._agi_pgd(model, x, init, l, eps, max_iter)
    return PM._reduce(step_grad).detach()


PM._agi_map = _agi_map_cifar                                     # CIFAR-aware target-class selection


# --------------------------------------------------------------------------- #
# Model wrapper + builder -- identical to ExplanationCifarBaselineRobustnessBenchmarkIG.py.
# RobustBench nets take [0,1] and normalise internally, so `normalize` is the identity and IG lives
# in [0,1] space. `.mean` is kept for interface parity with the baseline wrapper.
# --------------------------------------------------------------------------- #
class CifarModel(nn.Module):
    def __init__(self, net, mean):
        super().__init__()
        self.model = net                                             # [0,1] -> logits
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))

    def normalize(self, x):
        return x                                                     # identity (net handles its own norm)

    def forward(self, x):
        return self.model(x)


def build_model_cifar(args, device):
    from robustbench.utils import load_model
    net = load_model(model_name=args.model_name, dataset=args.dataset,
                     threat_model=args.threat_model, model_dir=args.model_dir)
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    beta_modules = G.replace_relu_with_beta_activation(net)          # WRN uses nn.ReLU -> softplus-swappable
    mean = CIFAR100_MEAN if args.dataset == "cifar100" else CIFAR10_MEAN
    model = CifarModel(net, mean).to(device).eval()
    cats = CIFAR10_CLASSES if args.dataset == "cifar10" else [str(i) for i in range(100)]
    return model, cats, beta_modules


# --------------------------------------------------------------------------- #
# CIFAR data (torchvision, ToTensor -> [0,1]); returns (image, label, name).
# Identical to the CIFAR baseline file.
# --------------------------------------------------------------------------- #
class CifarWithNames(Dataset):
    def __init__(self, base, prefix, n):
        self.base, self.n = base, n
        self.files = [f"{prefix}_{i:05d}" for i in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, self.files[i]


def _cifar_base(dataset, data_dir):
    from torchvision import datasets, transforms
    ds_cls = datasets.CIFAR100 if dataset == "cifar100" else datasets.CIFAR10
    return ds_cls(root=data_dir, train=False, download=True, transform=transforms.ToTensor())


# --------------------------------------------------------------------------- #
# Run loop -- mirrors the CIFAR baseline run (metrics, csv, plots, summary); only the method set and
# the output-folder family (igcifarpath_) differ. The dispatch to blur_ig / guided_ig / agi and the
# surrogate attack come from the patched BB (PM), exactly as on ImageNet.
# --------------------------------------------------------------------------- #
def run_cifar(args):
    G.set_seed(args.seed)
    device = torch.device(args.device)
    model, categories, beta_modules = build_model_cifar(args, device)

    base = _cifar_base(args.dataset, args.data_dir)
    n_img = min(args.max_images, len(base)) if args.max_images else len(base)
    dataset = CifarWithNames(base, args.dataset, n_img)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model_label = f"{args.dataset}_{args.model_name}"
    out_dir = args.out_dir or os.path.join(
        "results", f"igcifarpath_{args.dataset}_{args.model_name}_{args.method}_img{n_img}")
    os.makedirs(out_dir, exist_ok=True)
    mnames = ["mse", "pcc", "ssim", "spearman", "topk"]
    qual_dir, quant_dir = os.path.join(out_dir, "qualitative"), os.path.join(out_dir, "quantitative")
    n_qual = 0 if args.no_plots else min(args.n_qual, n_img)
    qual_names = set(dataset.files[i] for i in _random.Random(args.seed).sample(range(n_img), n_qual))

    print(f"\n########## method={args.method} | {model_label} | images={n_img} | eps={args.eps} | "
          f"steps={args.steps} | beta {'on' if (not args.no_beta_growth) and beta_modules else 'off'} | "
          f"out={out_dir} ##########")

    summary = []
    for eps_255 in args.eps:
        eps = eps_255 / 255.0
        lr = args.lr_factor * eps
        print(f"\n{'=' * 70}\n{args.method} | eps = {eps_255}/255   (Adam lr = {lr:.6f})\n{'=' * 70}")
        rows, qual_samples, cols = [], [], {}
        n = n_clean = n_unchanged = 0
        tag = f"eps{eps_255:g}".replace(".", "p")
        t0 = time.time()

        for bi, (x, y, names) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed * 100000 + bi)
            cache = BB.build_cache(args.method, x, None, args, gen)

            x_adv, org_idx = BB.topk_attack(model, x, args.method, cache, args, beta_modules, eps, lr)

            h_o = BB.ig_core(model, x, args.method, cache, org_idx, args, create_graph=False).detach()
            with torch.no_grad():
                acc_o = F.softmax(model.model(x), dim=1)
                logits_a = model.model(x_adv)
                acc_a = F.softmax(logits_a, dim=1)
                pred_o, pred_a = org_idx, logits_a.argmax(dim=1)
            h_a = BB.ig_core(model, x_adv, args.method, cache, org_idx, args, create_graph=False).detach()

            with torch.no_grad():
                unchanged = pred_a == pred_o
                out_change = (acc_a - acc_o).norm(dim=1)
                linf = (x_adv - x).abs().flatten(1).max(1).values * 255
                img_mse = ((x_adv - x) ** 2).flatten(1).mean(1)
                img_ssim = G.ssim(x_adv, x)
                res = G.expl_metrics(h_a, h_o, args.topk)

            n += len(y)
            n_clean += (pred_o == y).sum().item()
            n_unchanged += unchanged.sum().item()

            for i in range(len(y)):
                row = {"filename": names[i], "baseline": args.method, "model": model_label,
                       "true_idx": y[i].item(), "clean_pred_idx": pred_o[i].item(),
                       "adv_pred_idx": pred_a[i].item(),
                       "clean_correct": int(pred_o[i].item() == y[i].item()),
                       "label_unchanged": int(unchanged[i].item()),
                       "output_change_l2": out_change[i].item(),
                       "linf_x255": linf[i].item(), "img_mse": img_mse[i].item(),
                       "img_ssim": img_ssim[i].item()}
                for m in mnames:
                    row[f"adv_vs_orig_{m}"] = res[m][i].item()
                rows.append(row)
                for kname in ["output_change_l2", "linf_x255", "img_mse", "img_ssim"] + \
                             [f"adv_vs_orig_{m}" for m in mnames]:
                    cols.setdefault(kname, []).append(row[kname])

                if names[i] in qual_names:
                    G.save_qualitative(
                        os.path.join(qual_dir, tag, names[i]), x[i], x_adv[i], h_o[i], h_a[i],
                        caption=f"{names[i]} | method={args.method} | eps={eps_255}/255 | {model_label} | "
                                f"pred {categories[pred_o[i].item()]} -> {categories[pred_a[i].item()]} | "
                                f"PCC={row['adv_vs_orig_pcc']:.3f}  top-k={row['adv_vs_orig_topk']:.3f}")
                    qual_samples.append({"name": names[i], "x": x[i].cpu(), "x_adv": x_adv[i].cpu(),
                                         "h_o": h_o[i].cpu(), "h_a": h_a[i].cpu(),
                                         "pred_o": categories[pred_o[i].item()],
                                         "pred_a": categories[pred_a[i].item()],
                                         "pcc_ao": row["adv_vs_orig_pcc"]})

            print(f"  img {bi + 1:3d}/{n_img} | unchanged {n_unchanged / n:.3f} | "
                  f"median PCC {np.median(cols['adv_vs_orig_pcc']):.3f} | "
                  f"median top-k {np.median(cols['adv_vs_orig_topk']):.3f}")

        elapsed = time.time() - t0
        med = {k: float(np.median(v)) for k, v in cols.items()}
        mean = {k: float(np.mean(v)) for k, v in cols.items()}
        print(f"\n  Images {n} ({elapsed:.1f}s) | clean acc {n_clean / n:.4f} | "
              f"decision unchanged {n_unchanged / n:.4f}")
        print(f"  adv vs orig IG : PCC {med['adv_vs_orig_pcc']:.3f}  SSIM {med['adv_vs_orig_ssim']:.3f}  "
              f"Spearman {med['adv_vs_orig_spearman']:.3f}  top-k {med['adv_vs_orig_topk']:.3f}")

        if not args.no_plots:
            G.save_quantitative_eps(os.path.join(quant_dir, tag), cols, eps_255, mnames)
            G.save_qualitative_grid(os.path.join(qual_dir, tag, "grid"), qual_samples, args.grid_rows)
        with open(os.path.join(out_dir, f"per_image_{tag}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        summary.append({"baseline": args.method, "model": model_label, "eps_x255": eps_255,
                        "n_images": n, "clean_acc": n_clean / n, "decision_unchanged": n_unchanged / n,
                        "seconds": round(elapsed, 1),
                        **{f"median_{k}": v for k, v in med.items()},
                        **{f"mean_{k}": v for k, v in mean.items()}})

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2, default=str)
    if not args.no_plots:
        G.save_quantitative_summary(quant_dir, summary)

    print(f"\n{args.method}/{model_label} ->")
    print(f"{'eps(/255)':>10}{'unchanged':>11}{'PCC a-o':>9}{'Spear a-o':>11}{'top-k a-o':>11}{'img SSIM':>10}")
    for s in summary:
        print(f"{s['eps_x255']:>10g}{s['decision_unchanged']:>11.3f}{s['median_adv_vs_orig_pcc']:>9.3f}"
              f"{s['median_adv_vs_orig_spearman']:>11.3f}{s['median_adv_vs_orig_topk']:>11.3f}"
              f"{s['median_img_ssim']:>10.4f}")
    print(f"\nResults -> {out_dir}")


# --------------------------------------------------------------------------- #
# Collate CIFAR straight-line baselines (igcifar_*) + CIFAR path methods (igcifarpath_*) together.
# --------------------------------------------------------------------------- #
def collate_all(results_root="results"):
    files = sorted(glob.glob(os.path.join(results_root, "igcifar_*", "summary.csv")) +
                   glob.glob(os.path.join(results_root, "igcifarpath_*", "summary.csv")))
    if not files:
        print(f"No results/igcifar_* or results/igcifarpath_* summaries under '{results_root}'.")
        return
    rows = []
    for f in files:
        with open(f, newline="") as fh:
            rows.extend(list(csv.DictReader(fh)))
    for r in rows:
        for k, v in r.items():
            if k not in ("baseline", "model"):
                try:
                    r[k] = float(v)
                except (ValueError, TypeError):
                    pass
    out = os.path.join(results_root, "igcifarall_RANKING.csv")
    keys = ["baseline", "model", "eps_x255", "n_images", "clean_acc", "decision_unchanged",
            "median_adv_vs_orig_pcc", "median_adv_vs_orig_spearman",
            "median_adv_vs_orig_ssim", "median_adv_vs_orig_topk", "median_img_ssim"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r.get("model", ""), r.get("eps_x255", 0),
                                             r.get("median_adv_vs_orig_pcc", 1e9))):
            w.writerow(r)
    print(f"\n{'=' * 84}\nCIFAR IG robustness: straight-line baselines + path methods "
          f"(lower PCC/top-k = less robust)\n{'=' * 84}")
    for model in sorted(set(r["model"] for r in rows)):
        for eps in sorted(set(r["eps_x255"] for r in rows if r["model"] == model)):
            sub = [r for r in rows if r["model"] == model and r["eps_x255"] == eps]
            sub.sort(key=lambda r: r["median_adv_vs_orig_pcc"], reverse=True)
            cacc = sub[0].get("clean_acc", 0)
            print(f"\n  {model} | eps={eps:g}/255 | clean acc {cacc:.3f}   (MOST -> LEAST robust by median PCC)")
            print(f"    {'method':>14}{'PCC':>8}{'Spear':>8}{'SSIM':>8}{'top-k':>8}{'unchanged':>11}")
            for r in sub:
                print(f"    {r['baseline']:>14}{r['median_adv_vs_orig_pcc']:>8.3f}"
                      f"{r['median_adv_vs_orig_spearman']:>8.3f}{r['median_adv_vs_orig_ssim']:>8.3f}"
                      f"{r['median_adv_vs_orig_topk']:>8.3f}{r['decision_unchanged']:>11.3f}")
    print(f"\nRanking table -> {out}")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collate", action="store_true",
                   help="rank CIFAR baselines (igcifar_*) + path methods (igcifarpath_*) together")
    p.add_argument("--results_root", default="results")
    # model / data (same as the CIFAR baseline file)
    p.add_argument("--model_name", default="Standard", help="RobustBench model id (Standard, Carmon2019Unlabeled, ...)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--threat_model", default="Linf", choices=["Linf", "L2", "corruptions"])
    p.add_argument("--model_dir", default="./models")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--method", default="blur_ig", choices=PATH_METHODS)
    p.add_argument("--out_dir", default=None)
    # attack / IG (CIFAR-light, matching the CIFAR baseline defaults)
    p.add_argument("--eps", type=float, nargs="+", default=[0.5, 1.0], help="L_inf in 1/255")
    p.add_argument("--steps", type=int, default=200, help="attack steps (smaller than ImageNet; CIFAR is cheap)")
    p.add_argument("--lr_factor", type=float, default=0.1)
    p.add_argument("--num_summands", type=int, default=20, help="surrogate straight-IG path points (guided/agi)")
    p.add_argument("--pref_expl", type=float, default=100.0)
    p.add_argument("--pref_out", type=float, default=1e6)
    p.add_argument("--topk", type=int, default=200, help="k for the top-k attack & metric (32x32 -> smaller k)")
    # blur_ig (max_sigma scaled down for 32x32; ImageNet uses 50 for 224px)
    p.add_argument("--blurig_max_sigma", type=float, default=10.0, help="max Gaussian sigma (Blur IG), 32x32-scaled")
    p.add_argument("--blurig_steps", type=int, default=30, help="blur-path steps")
    p.add_argument("--blurig_grad_step", type=float, default=0.01, help="finite-diff step for d(blur)/d(sigma)")
    # guided_ig
    p.add_argument("--guided_steps", type=int, default=128, help="Guided IG path steps")
    p.add_argument("--guided_fraction", type=float, default=0.25, help="fraction of features moved per step")
    p.add_argument("--guided_max_dist", type=float, default=0.02, help="max L1 deviation from straight line")
    # agi (target classes capped to the dataset's class count internally)
    p.add_argument("--agi_eps", type=float, default=0.05, help="AGI adversarial step size")
    p.add_argument("--agi_iter", type=int, default=15, help="AGI max adversarial-search iterations")
    p.add_argument("--agi_topk", type=int, default=15, help="AGI target classes (capped to num_classes-1)")
    # unused by path methods but kept for arg-parity with the base IG recipe
    p.add_argument("--blur_sigma", type=float, default=2.0)
    p.add_argument("--gauss_std", type=float, default=0.3)
    p.add_argument("--gauss_k", type=int, default=1)
    p.add_argument("--eg_k", type=int, default=8)
    p.add_argument("--eg_summands", type=int, default=8)
    p.add_argument("--eg_pool", type=int, default=64)
    # bookkeeping / plotting
    p.add_argument("--max_images", type=int, default=200)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_qual", type=int, default=10)
    p.add_argument("--grid_rows", type=int, default=5)
    p.add_argument("--no_plots", action="store_true")
    p.add_argument("--no_beta_growth", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.collate:
        collate_all(args.results_root)
        return

    # BB.run uses an internal "baseline" field; path files map it to the method name.
    args.baseline = args.method
    run_cifar(args)


if __name__ == "__main__":
    main()
