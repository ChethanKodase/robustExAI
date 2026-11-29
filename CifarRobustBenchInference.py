"""
Load a RobustBench CIFAR classifier + CIFAR data and run clean-accuracy inference.
=================================================================================

Starter / sanity check for extending the IG baseline-robustness benchmark to CIFAR. RobustBench
ships both STANDARD and ADVERSARIALLY-TRAINED CIFAR-10/100 classifiers (ResNet / WideResNet
variants), so later you can ask: does the baseline/path robustness ranking hold on a robust
classifier the same way it does on a standard one?

IMPORTANT: RobustBench models consume inputs in [0, 1] and apply their normalisation INTERNALLY.
Do NOT apply CIFAR mean/std yourself -- feeding normalised inputs double-normalises and silently
destroys accuracy. This file keeps data in [0, 1] on purpose.

Install (one-off):
    pip install git+https://github.com/RobustBench/robustbench.git
    # pulls autoattack + a few deps; downloads model weights & data on first run.

Usage:
    # standard (non-robust) baseline classifier
    python CifarRobustBenchInference.py --model_name Standard --dataset cifar10
    # an L_inf adversarially-trained (robust) classifier
    python CifarRobustBenchInference.py --model_name Carmon2019Unlabeled --dataset cifar10 --threat_model Linf
    # CIFAR-100
    python CifarRobustBenchInference.py --model_name Standard --dataset cifar100

A few robust CIFAR-10 (Linf) model_names to try: Carmon2019Unlabeled, Gowal2021Improving_28_10_ddpm_100m,
Wang2023Better_WRN-28-10. Browse the full list at https://robustbench.github.io/ .


cd /data1/chethan/robustExAI
uv add "git+https://github.com/RobustBench/robustbench.git"

uv run python CifarRobustBenchInference.py --model_name Standard --dataset cifar10

"""

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


def build_loader(dataset, data_dir, n_examples, batch_size, source):
    """Return a DataLoader of (image in [0,1], label). No normalisation (the model does it)."""
    if source == "torchvision":
        from torchvision import datasets, transforms
        to_tensor = transforms.ToTensor()                       # PIL -> [0,1] float, shape [3,32,32]
        ds_cls = datasets.CIFAR100 if dataset == "cifar100" else datasets.CIFAR10
        test = ds_cls(root=data_dir, train=False, download=True, transform=to_tensor)
        if n_examples:
            test = Subset(test, range(min(n_examples, len(test))))
        return DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=2)

    # robustbench loader -> tensors already in [0,1]
    from robustbench.data import load_cifar10, load_cifar100
    loader_fn = load_cifar100 if dataset == "cifar100" else load_cifar10
    x, y = loader_fn(n_examples=n_examples or 10000, data_dir=data_dir)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default="Standard",
                   help="RobustBench model id (e.g. Standard, Carmon2019Unlabeled)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--threat_model", default="Linf", choices=["Linf", "L2", "corruptions"])
    p.add_argument("--n_examples", type=int, default=1000, help="# test images (0 = all 10000)")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--model_dir", default="./models", help="where RobustBench caches weights")
    p.add_argument("--data_source", default="torchvision", choices=["torchvision", "robustbench"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--show", type=int, default=8, help="# example predictions to print")
    args = p.parse_args()
    device = torch.device(args.device)

    try:
        from robustbench.utils import load_model
    except ImportError:
        raise SystemExit("robustbench not installed. Run:\n"
                         "  pip install git+https://github.com/RobustBench/robustbench.git")

    print(f"Loading RobustBench model '{args.model_name}' "
          f"({args.dataset}, {args.threat_model}) ...")
    model = load_model(model_name=args.model_name, dataset=args.dataset,
                       threat_model=args.threat_model, model_dir=args.model_dir).to(device).eval()
    for q in model.parameters():
        q.requires_grad_(False)
    n_params = sum(t.numel() for t in model.parameters())
    print(f"  loaded: {n_params/1e6:.1f}M params on {device}")

    loader = build_loader(args.dataset, args.data_dir, args.n_examples, args.batch_size, args.data_source)

    correct = total = 0
    rmin, rmax = float("inf"), float("-inf")
    examples = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        rmin, rmax = min(rmin, x.min().item()), max(rmax, x.max().item())
        with torch.no_grad():
            logits = model(x)                                   # x in [0,1]; model normalises internally
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
        for i in range(len(y)):
            if len(examples) < args.show:
                conf = F.softmax(logits[i], dim=0)[pred[i]].item()
                examples.append((y[i].item(), pred[i].item(), conf))

    print(f"\ninput range seen: [{rmin:.3f}, {rmax:.3f}]  (should be ~[0,1] -- NOT normalised)")
    print(f"clean accuracy: {correct}/{total} = {correct/total:.4f}")
    names = CIFAR10_CLASSES if args.dataset == "cifar10" else None
    print("\nexample predictions (true -> pred, confidence):")
    for t, pr, c in examples:
        if names:
            print(f"  {names[t]:>12}  ->  {names[pr]:>12}   {c:.3f}  {'OK' if t == pr else 'x'}")
        else:
            print(f"  class {t:>3}  ->  class {pr:>3}   {c:.3f}  {'OK' if t == pr else 'x'}")


if __name__ == "__main__":
    main()
