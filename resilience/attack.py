import numpy as np
import torch


def pixel_mask(n_images, n_pixels, rho, rng, device):
    mask = torch.zeros(n_images, n_pixels, dtype=torch.bool, device=device)
    k = int(round(rho * n_pixels))
    if k <= 0:
        return mask
    for i in range(n_images):
        idx = rng.choice(n_pixels, size=min(k, n_pixels), replace=False)
        mask[i, torch.as_tensor(idx, device=device)] = True
    return mask


def apply_pixel_attack(images, mask, polarity):
    flat = images.reshape(images.size(0), -1).clone()
    low, high = float(flat.min()), float(flat.max())
    flat[mask] = high if polarity > 0 else low
    return flat.reshape(images.shape)


def attack_score(objective, rec, labels, dynamic):
    if objective == "misclass":
        score = rec["f_ptrue"].astype(np.float64)
        if dynamic:
            score = np.mean([score, rec["e1_ptrue"], rec["e2_ptrue"]], axis=0)
        return score
    if objective == "cost":
        if dynamic:
            return np.maximum(rec["e1_p1"].max(0), rec["e2_p1"].max(0)).astype(np.float64)
        return -rec["spikes"].sum(axis=(0, 1)).astype(np.float64)
    if objective == "premature":
        wrong = [
            np.where(rec[f"e{e}_pred"] == labels[None, :], rec[f"e{e}_p2"], rec[f"e{e}_p1"]).max(0) for e in (1, 2)
        ]
        return -np.maximum(wrong[0], wrong[1]).astype(np.float64)
    raise ValueError(f"unknown objective: {objective}")


def worst_of_k(images, labels, rho, rng, k, run, objective, dynamic):
    labels = labels.numpy()
    n_images, n_pixels = images.size(0), int(np.prod(images.shape[1:]))
    best = images.clone()
    best_score = attack_score(objective, run(images), labels, dynamic)
    for _ in range(k):
        for polarity in (+1, -1):
            mask = pixel_mask(n_images, n_pixels, rho, rng, images.device)
            candidate = apply_pixel_attack(images, mask, polarity)
            score = attack_score(objective, run(candidate), labels, dynamic)
            better = torch.as_tensor(score < best_score)
            best[better] = candidate[better]
            best_score = np.where(better.numpy(), score, best_score)
    return best
