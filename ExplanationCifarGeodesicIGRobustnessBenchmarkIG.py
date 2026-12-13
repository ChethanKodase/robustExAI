"""
CIFAR counterpart of the Geodesic Integrated Gradients (GIG) robustness benchmark.
=================================================================================

This is to ExplanationGeodesicIGRobustnessBenchmarkIG.py what
ExplanationCifarPathMethodsRobustnessBenchmarkIG.py is to the ImageNet path-methods file:
the SAME geodesic IG map and the SAME adaptive (BPDA surrogate) attack, but on CIFAR-10/100
with RobustBench classifiers (32x32 images, small models) so it is light enough for a student
assignment. It imports the ImageNet GIG file and reuses -- unchanged -- its geodesic path
optimisation, attribution, surrogate attack, metrics and plots, and takes the EXACT CIFAR
model/data loading from the CIFAR baseline file. Only the model and data change.

GIG (Salek et al., "Using the Path of Least Resistance to Explain Deep Networks", arXiv:2502.12108)
replaces IG's straight line with a geodesic under the model-induced metric <grad F, grad F>: the path
of least resistance that bends around high-gradient regions. The interior path points are optimised to
minimise  beta*sum||grad F(p_k)|| + lam_dist*sum||p_k - p_k^straight||^2  (a double-backward per step),
then attributed along. Baseline is black for both GIG and its straight-IG surrogate, so GIG vs. the
`black` baseline isolates the pure effect of the geodesic path.

Adaptivity: as for guided_ig / agi, the path optimisation is non-differentiable to attack, so the
forward/report map is the true geodesic-path IG and the ATTACK uses a straight-line-IG (black) surrogate
gradient (BPDA). Reported robustness is a LOWER BOUND -- strengthen with an unrolled attack before any
robustness claim.

Tuning note: GIG's geodesic hyper-parameters (--gig_beta, --gig_lam_dist, --gig_geo_iters, --gig_lr) have
no reference values -- tune them so the geodesic map actually differs from the straight black-baseline IG
but stays stable. The optimisation differentiates ||grad F|| w.r.t. the path (a double-backward); its
second-order signal comes through the softmax, so it works on these ReLU WideResNets too (verified: the
geodesic does move away from the straight path on RobustBench CIFAR models). If GIG's map nonetheless ends
up equal to the `black` map, the geodesic did not move -- raise --gig_beta or lower --gig_lam_dist.

Why RobustBench: it ships both STANDARD and ADVERSARIALLY-TRAINED CIFAR models. RobustBench nets consume
[0,1] and (if needed) normalise INTERNALLY, so IG lives in [0,1] pixel space and the wrapper's `normalize`
is the identity.

Prereqs (first time; on the server, via uv):
    uv add "git+https://github.com/RobustBench/robustbench.git" "setuptools<81"

Usage (GIG is the most expensive method -- a path optimisation per image; start small):
    uv run python ExplanationCifarGeodesicIGRobustnessBenchmarkIG.py --model_name Standard --dataset cifar10 --max_images 100 --eps 0.5 1
    uv run python ExplanationCifarGeodesicIGRobustnessBenchmarkIG.py --model_name Carmon2019Unlabeled --dataset cifar10 --max_images 100 --eps 0.5 1
    uv run python ExplanationCifarGeodesicIGRobustnessBenchmarkIG.py --collate   # ranks CIFAR baselines + path + geodesic together

Results -> results/igcifarpath_<dataset>_<model_name>_gig_img<N>/   (shares the igcifarpath_ family, so the
same collate ranks GIG together with the straight-line baselines (igcifar_*) and the path methods, into
results/igcifarall_RANKING.csv).


export CUDA_VISIBLE_DEVICES=1
cd /data1/chethan/robustExAI
conda deactivate             
source .venv/bin/activate  
uv run python ExplanationCifarGeodesicIGRobustnessBenchmarkIG.py --model_name Standard --dataset cifar10 --max_images 100 --eps 0.5 1 2 4
uv run python ExplanationCifarGeodesicIGRobustnessBenchmarkIG.py --model_name Carmon2019Unlabeled --dataset cifar10 --max_images 100 --eps 0.5 1 2 4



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
# Import the ImageNet GIG file and reuse ITS BB instance: importing it monkeypatches that BB's
# ig_core / topk_attack / build_cache so "gig" dispatches to the geodesic map and the BPDA surrogate
# attack is in place. (Creating our own BB would NOT be patched.)
_spec = importlib.util.spec_from_file_location(
    "geobench", os.path.join(HERE, "ExplanationGeodesicIGRobustnessBenchmarkIG.py"))
GG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GG)
BB = GG.BB          # base-benchmark module patched with the geodesic dispatch + surrogate attack
G = BB.G            # shared library (metrics, plots, beta helpers, set_seed)

METHOD = GG.METHOD                                               # "gig"
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR100_MEAN = [0.5071, 0.4865, 0.4409]
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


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
# Identical to the CIFAR baseline / path files.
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
# Run loop -- mirrors the CIFAR baseline/path run (metrics, csv, plots, summary); only the method
# ("gig") and the output-folder suffix differ. The geodesic map + surrogate attack come from the
# patched BB (GG), exactly as on ImageNet.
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
        "results", f"igcifarpath_{args.dataset}_{args.model_name}_{METHOD}_img{n_img}")
    os.makedirs(out_dir, exist_ok=True)
    mnames = ["mse", "pcc", "ssim", "spearman", "topk"]
    qual_dir, quant_dir = os.path.join(out_dir, "qualitative"), os.path.join(out_dir, "quantitative")
    n_qual = 0 if args.no_plots else min(args.n_qual, n_img)
    qual_names = set(dataset.files[i] for i in _random.Random(args.seed).sample(range(n_img), n_qual))

    print(f"\n########## method={METHOD} | {model_label} | images={n_img} | eps={args.eps} | "
          f"steps={args.steps} | gig_geo_iters={args.gig_geo_iters} | "
          f"beta {'on' if (not args.no_beta_growth) and beta_modules else 'off'} | out={out_dir} ##########")

    summary = []
    for eps_255 in args.eps:
        eps = eps_255 / 255.0
        lr = args.lr_factor * eps
        print(f"\n{'=' * 70}\n{METHOD} | eps = {eps_255}/255   (Adam lr = {lr:.6f})\n{'=' * 70}")
        rows, qual_samples, cols = [], [], {}
        n = n_clean = n_unchanged = 0
        tag = f"eps{eps_255:g}".replace(".", "p")
        t0 = time.time()

        for bi, (x, y, names) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            gen = torch.Generator(device=device).manual_seed(args.seed * 100000 + bi)
            cache = BB.build_cache(METHOD, x, None, args, gen)

            x_adv, org_idx = BB.topk_attack(model, x, METHOD, cache, args, beta_modules, eps, lr)

            h_o = BB.ig_core(model, x, METHOD, cache, org_idx, args, create_graph=False).detach()
            with torch.no_grad():
                acc_o = F.softmax(model.model(x), dim=1)
                logits_a = model.model(x_adv)
                acc_a = F.softmax(logits_a, dim=1)
                pred_o, pred_a = org_idx, logits_a.argmax(dim=1)
            h_a = BB.ig_core(model, x_adv, METHOD, cache, org_idx, args, create_graph=False).detach()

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
                row = {"filename": names[i], "baseline": METHOD, "model": model_label,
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
                        caption=f"{names[i]} | method={METHOD} | eps={eps_255}/255 | {model_label} | "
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

        summary.append({"baseline": METHOD, "model": model_label, "eps_x255": eps_255,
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

    print(f"\n{METHOD}/{model_label} ->")
    print(f"{'eps(/255)':>10}{'unchanged':>11}{'PCC a-o':>9}{'Spear a-o':>11}{'top-k a-o':>11}{'img SSIM':>10}")
    for s in summary:
        print(f"{s['eps_x255']:>10g}{s['decision_unchanged']:>11.3f}{s['median_adv_vs_orig_pcc']:>9.3f}"
              f"{s['median_adv_vs_orig_spearman']:>11.3f}{s['median_adv_vs_orig_topk']:>11.3f}"
              f"{s['median_img_ssim']:>10.4f}")
    print(f"\nResults -> {out_dir}")


# --------------------------------------------------------------------------- #
# Collate CIFAR straight-line baselines (igcifar_*) + CIFAR path/geodesic methods (igcifarpath_*).
# Identical combined ranking to ExplanationCifarPathMethodsRobustnessBenchmarkIG.py --collate.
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
    print(f"\n{'=' * 84}\nCIFAR IG robustness: straight-line + path + geodesic "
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
                   help="rank CIFAR baselines (igcifar_*) + path/geodesic (igcifarpath_*) together")
    p.add_argument("--results_root", default="results")
    # model / data (same as the CIFAR baseline file)
    p.add_argument("--model_name", default="Standard", help="RobustBench model id (Standard, Carmon2019Unlabeled, ...)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--threat_model", default="Linf", choices=["Linf", "L2", "corruptions"])
    p.add_argument("--model_dir", default="./models")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--out_dir", default=None)
    # attack / IG (CIFAR-light, matching the CIFAR baseline defaults)
    p.add_argument("--eps", type=float, nargs="+", default=[0.5, 1.0], help="L_inf in 1/255")
    p.add_argument("--steps", type=int, default=200, help="attack steps (smaller than ImageNet; CIFAR is cheap)")
    p.add_argument("--lr_factor", type=float, default=0.1)
    p.add_argument("--num_summands", type=int, default=20, help="surrogate straight-IG path points")
    p.add_argument("--pref_expl", type=float, default=100.0)
    p.add_argument("--pref_out", type=float, default=1e6)
    p.add_argument("--topk", type=int, default=200, help="k for the top-k attack & metric (32x32 -> smaller k)")
    # GIG geodesic knobs (no reference values -- tune so the path differs from straight but stays stable)
    p.add_argument("--gig_steps", type=int, default=20, help="path points S")
    p.add_argument("--gig_geo_iters", type=int, default=50, help="path-optimisation Adam steps")
    p.add_argument("--gig_beta", type=float, default=1.0, help="weight on sum||grad F|| (least resistance)")
    p.add_argument("--gig_lam_dist", type=float, default=0.1, help="weight on stay-near-straight")
    p.add_argument("--gig_lr", type=float, default=0.01, help="path-optimisation lr")
    # unused by GIG but kept for arg-parity with the base IG recipe
    p.add_argument("--blur_sigma", type=float, default=2.0)
    p.add_argument("--gauss_std", type=float, default=0.3)
    p.add_argument("--gauss_k", type=int, default=1)
    p.add_argument("--eg_k", type=int, default=8)
    p.add_argument("--eg_summands", type=int, default=8)
    p.add_argument("--eg_pool", type=int, default=64)
    # bookkeeping / plotting
    p.add_argument("--max_images", type=int, default=100, help="GIG is the slowest method; start small")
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

    # single method; BB.run-style code uses an internal "method"/"baseline" field.
    args.method = METHOD
    args.baseline = METHOD
    run_cifar(args)


if __name__ == "__main__":
    main()
