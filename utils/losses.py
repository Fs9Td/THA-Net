"""THA-Net losses for event segmentation, local motion consistency and persistence gating."""

import torch


def _segmentation(probability, target, cfg):
    probability = probability.float().clamp(1e-6, 1.0 - 1e-6)
    target = target.float()
    pt = torch.where(target > 0.5, probability, 1.0 - probability)
    alpha = cfg["focal_alpha"]
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    focal = (-alpha_t * (1.0 - pt).pow(cfg["focal_gamma"]) * pt.log()).mean()
    dice = 1.0 - (2.0 * (probability * target).sum() + 1.0) / (probability.sum() + target.sum() + 1.0)
    return focal + cfg["dice_weight"] * dice


def _persistence_loss(output, parent, foreground, cfg):
    rho = output["persistence"].flatten().float().clamp(1e-6, 1.0 - 1e-6)
    # A parent voxel is positive if it contains a target event. Average the two
    # groups separately so an empty group contributes zero loss.
    positive = torch.zeros_like(rho)
    positive.index_add_(0, parent, foreground.float())
    positive = positive > 0
    hard = (~positive) & (output["activity"] > cfg["persistence_activity_threshold"])
    loss_pos = -(torch.log1p(-rho) * positive).sum() / positive.sum().clamp_min(1)
    loss_bg = -(rho.log() * hard).sum() / hard.sum().clamp_min(1)
    return loss_pos + loss_bg


def _motion_loss(output, parent, coords, foreground, config):
    # For each foreground event, sample up to 32 later events at evenly spaced
    # indices within the time window.
    cfg = config["loss"]
    pred = (output["motion"].float() * output["alpha"].float().unsqueeze(-1)).sum(dim=1)
    selected = foreground.nonzero(as_tuple=False).flatten()
    if len(selected) < 2:
        return pred.sum() * 0
    time = coords[selected, 0] * (config["data"]["window_ms"] + cfg["motion_pair_time"] + 1) + coords[selected, 3]
    time, order = time.sort()
    selected = selected[order]
    start = torch.searchsorted(time, time, right=True)
    stop = torch.searchsorted(time, time + cfg["motion_pair_time"], right=True)
    width = stop - start
    slots = torch.arange(32, device=coords.device)
    offset = torch.div(slots * width[:, None].clamp_min(32), 32, rounding_mode="floor")
    ii, jj = (offset < width[:, None]).nonzero(as_tuple=True)
    i = selected[ii]
    j = selected[start[ii] + offset[ii, jj]]
    dr = (coords[j, 1:3] - coords[i, 1:3]).float()
    dt = (coords[j, 3] - coords[i, 3]).float()
    radius = cfg["motion_pair_radius"]
    keep = dr.abs().amax(dim=1) <= radius
    # Convert velocity in pixels per millisecond to displacement in grid cells per time step.
    sx, sy, st = config["data"]["voxel_size"]
    speed = dr * dr.new_tensor([st / sx, st / sy]) / dt[:, None]
    w = torch.exp(-dt / cfg["motion_pair_time"] - dr.norm(dim=1) / radius)
    error = (pred[parent[i]] - speed).abs().sum(dim=1)
    return (w * keep * error).sum() / keep.sum().clamp_min(1)


def thanet_loss(output, batch, config):
    mapping = batch["event_to_voxel"]
    labels = batch["labels"]
    foreground = labels > 0.5
    parent = output["input_to_high"][mapping]
    cfg = config["loss"]
    seg = _segmentation(output["voxel_probability"].flatten()[mapping], labels, cfg)
    mot = _motion_loss(output, parent, batch["event_coords"], foreground, config)
    pg = _persistence_loss(output, parent, foreground, cfg)
    total = seg + cfg["motion_weight"] * mot + cfg["persistence_weight"] * pg
    return total, {"loss": total.detach(), "seg": seg.detach(), "motion": mot.detach(), "persistence": pg.detach()}
