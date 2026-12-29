import os

import numpy as np

E_SYNOP = 8.0e-12
E_NEURON = 30.0e-12
T_TICK = 10e-6
SCHEDULES = ("idealised", "realistic", "ctrl1", "ctrl10")

HERE = os.path.dirname(os.path.abspath(__file__))
TOPOLOGIES = os.path.join(HERE, "topologies")
EXPORTS = os.path.join(os.path.dirname(HERE), "lava_loihi_sim", "exports")
EXPORT_FILES = {
    ("mlp", "qsnn"): "mlp_qsnn.npz",
    ("mlp", "qdsnn"): "mlp_qdsnn.npz",
    ("lenet", "qsnn"): "lenet_qsnn_delay_T16.npz",
    ("lenet", "qdsnn"): "lenet_qdsnn_delay_hr_T16.npz",
}


class Topology:
    def __init__(self, fanout, out_dims, exit_after=None, pool_map=None):
        self.fanout = np.asarray(fanout, float)
        self.out_dims = np.asarray(out_dims, int)
        self.exit_after = None if exit_after is None else np.asarray(exit_after, int)
        self.pool_map = None if pool_map is None else np.asarray(pool_map, float)
        self.n_layers = len(self.out_dims)


def topology_path(arch, variant):
    if (arch, variant) in EXPORT_FILES:
        return os.path.join(EXPORTS, EXPORT_FILES[arch, variant])
    return os.path.join(TOPOLOGIES, f"{arch}_{variant}.npz")


def load_topology(arch, variant):
    path = topology_path(arch, variant)
    if not os.path.exists(path):
        script = f"resilience/topology_profile.py --arch {arch}"
        if (arch, variant) in EXPORT_FILES:
            script = f"lava_loihi_sim/sparq/export.py --arch {arch} --variant {variant}"
        raise FileNotFoundError(f"{path} is missing, create it with {script}")
    d = np.load(path)

    def optional(key):
        return d[key] if key in d.files and d[key].size else None

    if "out_dims" in d.files:
        out_dims = d["out_dims"]
        fanout = d["fanout"]
    else:
        out_dims = [d[f"w{k}"].shape[0] for k in range(int(d["n_layers"]))]
        fanout = d["ac_fanout"] if "ac_fanout" in d.files else out_dims
    return Topology(fanout, out_dims, optional("exit_after"), optional("pool_map"))


def _charge(synops, neurons, ticks):
    return dict(synops=synops, ticks=ticks, energy=synops * E_SYNOP + neurons * ticks * E_NEURON)


def sample_costs(rec, topology, exit_, tick, is_dynamic):
    spikes, inputs = rec["spikes"].astype(np.float64), rec["in_spikes"].astype(np.float64)
    n_lif, n_samples = spikes.shape[1:]
    n_layers, fanout = topology.n_layers, topology.fanout
    if n_lif + 1 != n_layers:
        raise RuntimeError(f"{n_lif} spiking layers recorded, the topology has {n_layers} layers")

    events = spikes
    if topology.pool_map is not None:
        linear, quadratic = topology.pool_map[1:].T[:, None, :, None]
        events = np.clip(linear * spikes + quadratic * spikes**2, 0, spikes)
    synops = np.concatenate([inputs[:, None, :] * fanout[0], events * fanout[1:][None, :, None]], axis=1)

    samples, last = np.arange(n_samples), np.asarray(tick) - 1
    per_layer = np.cumsum(synops, axis=0)[last, :, samples]
    total, last_tick = per_layer.sum(1), synops[last, :, samples].sum(1)
    neurons = np.append(topology.out_dims[:-1], 0)
    n_neurons, depth = neurons.sum(), np.full(n_samples, n_layers)
    if is_dynamic:
        exit_after, n_classes = topology.exit_after, topology.out_dims[-1]
        depth = np.where(exit_ < 3, exit_after[np.minimum(exit_, 2) - 1] + 1, n_layers)
        n_neurons = n_neurons + n_classes * len(exit_after)
        for layer in exit_after:
            total = total + np.cumsum(spikes[:, layer, :], axis=0)[last, samples] * n_classes
            last_tick = last_tick + spikes[last, layer, samples] * n_classes

    ticks = np.asarray(tick, np.float64) + depth
    on_path = np.arange(n_layers)[None, :] < depth[:, None]
    costs = dict(
        idealised=_charge((per_layer * on_path).sum(1), (neurons * on_path).sum(1), ticks),
        realistic=_charge(total, n_neurons, ticks),
    )
    for delay in (1, 10):
        extra = delay if is_dynamic else 0
        costs[f"ctrl{delay}"] = _charge(total + extra * last_tick, n_neurons, ticks + extra)
    return costs
