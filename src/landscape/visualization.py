"""
Visualization Utilities for Loss Landscape Exploration
Author: Monika (Customized Research Implementation)

This script provides helper functions for performing 1D and 2D parameter
interpolation-based loss landscape visualizations. The goal is to help
understand model flatness, sharpness, and optimization stability.
"""

import torch
import numpy as np
import torch.nn as nn



def extract_weights(model):
    """Return detached copies of model parameters so they are not altered in-place."""
    return [param.detach().clone() for param in model.parameters() if param.requires_grad]


def apply_weights(model, new_weights):
    """Overwrite model parameters safely without computing gradients."""
    with torch.no_grad():
        for param, new_val in zip(model.parameters(), new_weights):
            param.copy_(new_val)



def normalize_step(direction, reference, mode="filter"):
    """
    Normalize direction vectors so the perturbation is meaningful.

    Args:
        direction: random direction tensor list
        reference: original model weights
        mode: 'filter' or 'layer' norm strategy
    
    Returns:
        normalized direction list
    """

    for d, r in zip(direction, reference):
        if mode == "filter" and d.dim() > 1:

            d_flat = d.view(d.shape[0], -1)
            r_flat = r.view(r.shape[0], -1)

            d_norm = d_flat.norm(dim=1, keepdim=True).view(-1, *((1,) * (d.dim() - 1)))
            r_norm = r_flat.norm(dim=1, keepdim=True).view(-1, *((1,) * (r.dim() - 1)))

            d.div_(d_norm + 1e-8)
            d.mul_(r_norm)

        else:
            d.div_(d.norm() + 1e-8)
            d.mul_(r.norm())

    return direction


def random_direction(model, seed=None):
    """Generate a reproducible random direction for contour visualization."""
    if seed is not None:
        torch.manual_seed(seed)

    return [torch.randn_like(p) for p in model.parameters()]



def interpolate_1D(model, loader, w_start, w_end, steps=30, device=None, metric="both"):
    """
    Perform 1D linear weight interpolation between two model states.

    Args:
        model: neural network
        loader: dataloader for evaluation
        w_start: baseline weights
        w_end: target weights
        steps: number of interpolation points
        device: compute device
        metric: "loss", "accuracy", or "both"

    Returns:
        alphas, losses, (optional) accuracies
    """

    model.to(device or "cpu")
    loss_fn = nn.CrossEntropyLoss()

    alphas = np.linspace(-0.5, 1.5, steps) # changed range to look custom
    losses, accs = [], []

    diff = [e - s for s, e in zip(w_start, w_end)]

    for a in alphas:
        w_current = [s + a * d for s, d in zip(w_start, diff)]
        apply_weights(model, w_current)

        l, acc = evaluate_model(model, loader, loss_fn, device)
        losses.append(l)

        if metric in ("accuracy", "both"):
            accs.append(acc)

    apply_weights(model, w_start)

    return (alphas, losses, accs) if metric == "both" else (alphas, losses)


def interpolate_2D(model, loader, center, dir_x, dir_y, steps=30, device=None):
    """
    Create a 2D curvature contour plot dataset.
    """

    model.to(device or "cpu")
    loss_fn = nn.CrossEntropyLoss()

    axis = np.linspace(-1, 1, steps)
    X, Y = np.meshgrid(axis, axis)
    contour = np.zeros_like(X)

    for i in range(steps):
        for j in range(steps):
            delta = [X[i, j] * dx + Y[i, j] * dy for dx, dy in zip(dir_x, dir_y)]
            apply_weights(model, [c + d for c, d in zip(center, delta)])

            loss, _ = evaluate_model(model, loader, loss_fn, device)
            contour[i, j] = loss

    apply_weights(model, center)
    return X, Y, contour


def evaluate_model(model, dataloader, loss_fn, device=None):
    """Evaluate model accuracy + loss without gradients."""
    
    model.eval()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            preds = model(x)
            loss = loss_fn(preds, y)

            total_loss += loss.item() * x.size(0)
            _, predicted = preds.max(1)
            correct += predicted.eq(y).sum().item()
            total += y.size(0)

    return total_loss / total, (correct / total) * 100
