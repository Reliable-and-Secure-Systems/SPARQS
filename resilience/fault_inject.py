import numpy as np
import torch


def fp32_weight_tensors(model):
    return [
        (name, p)
        for name, p in model.named_parameters()
        if name.endswith("weight") and p.dtype == torch.float32 and p.dim() >= 2
    ]


def quantized_weight_modules(model):
    out = []
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        if callable(weight) and weight().is_quantized:
            out.append((name, module))
    return out


def int8_scale(weight):
    return float(weight.abs().max().clamp(min=1e-12)) / 127.0


def quantize_weights_inplace(model):
    with torch.no_grad():
        for _, p in fp32_weight_tensors(model):
            scale = int8_scale(p)
            p.copy_(torch.clamp(torch.round(p / scale), -127, 127) * scale)
    return model


def _draw_flips(sizes, bits_per_weight, n_flips, rng):
    offsets = np.cumsum([0] + [s * bits_per_weight for s in sizes])
    n_flips = min(n_flips, offsets[-1])
    if n_flips <= 0:
        return {}
    picks = rng.choice(offsets[-1], size=n_flips, replace=False)
    tensor = np.searchsorted(offsets, picks, side="right") - 1
    flips = {}
    for i in np.unique(tensor):
        local = picks[tensor == i] - offsets[i]
        flips[int(i)] = (local // bits_per_weight, local % bits_per_weight)
    return flips


def _flip_int8(weights, element, bit):
    raw = weights.astype(np.int8).reshape(-1).copy().view(np.uint8)
    raw[element] ^= np.uint8(1) << bit.astype(np.uint8)
    return torch.from_numpy(raw.view(np.int8).reshape(weights.shape).copy())


def snapshot_int8(model):
    snapshot = []
    for _, m in quantized_weight_modules(model):
        w, bias = m.weight(), m.bias()
        snapshot.append(
            (m, w.int_repr().clone(), float(w.q_scale()), int(w.q_zero_point()), None if bias is None else bias.clone())
        )
    return snapshot


def restore_int8(snapshot):
    for m, w_int, scale, zero_point, bias in snapshot:
        m.set_weight_bias(torch._make_per_tensor_quantized_tensor(w_int.clone(), scale, zero_point), bias)


def inject_int8(model, ber, rng, snapshot):
    sizes = [w_int.numel() for _, w_int, _, _, _ in snapshot]
    n_flips = int(round(ber * sum(sizes) * 8))
    for i, (element, bit) in _draw_flips(sizes, 8, n_flips, rng).items():
        m, w_int, scale, zero_point, bias = snapshot[i]
        faulty = _flip_int8(w_int.numpy(), element, bit)
        m.set_weight_bias(torch._make_per_tensor_quantized_tensor(faulty, scale, zero_point), bias)
    return n_flips


def snapshot_fp32(model):
    return [(p, p.detach().clone()) for _, p in fp32_weight_tensors(model)]


def restore_fp32(snapshot):
    with torch.no_grad():
        for p, original in snapshot:
            p.copy_(original)


def inject_int8_simulated(model, ber, rng, snapshot):
    sizes = [p.numel() for p, _ in snapshot]
    n_flips = int(round(ber * sum(sizes) * 8))
    with torch.no_grad():
        for i, (element, bit) in _draw_flips(sizes, 8, n_flips, rng).items():
            p, original = snapshot[i]
            scale = int8_scale(original)
            w_int = torch.clamp(torch.round(original / scale), -127, 127)
            faulty = _flip_int8(w_int.cpu().numpy(), element, bit)
            p.copy_((faulty.float() * scale).to(p.device, p.dtype))
    return n_flips


def inject_fp32(model, ber, rng, snapshot):
    sizes = [p.numel() for p, _ in snapshot]
    n_flips = int(round(ber * sum(sizes) * 32))
    with torch.no_grad():
        for i, (element, bit) in _draw_flips(sizes, 32, n_flips, rng).items():
            p, _ = snapshot[i]
            raw = p.detach().cpu().numpy().reshape(-1).copy().view(np.uint32)
            raw[element] ^= np.uint32(1) << bit.astype(np.uint32)
            p.copy_(torch.from_numpy(raw.view(np.float32).reshape(p.shape).copy()).to(p.device))
    return n_flips
