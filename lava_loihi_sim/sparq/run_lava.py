import argparse
import glob
import hashlib
import json
import os

import numpy as np
from lava.magma.core.run_conditions import RunSteps
from lava.proc.dense.process import Dense
from lava.proc.io.source import RingBuffer as SpikeSource

from fixed_point import decay_to_dv, load_export, split_bias
from winlif import WinLIF, run_config

READOUT_THRESHOLD = 2**20
ALL_TICKS = 2**30


def exit_path(export, i):
    if not export["exits"]:
        return export["layers"], int(export["T"]), 1.0
    exit_, ticks = int(export["exit_points"][i]), int(export["exit_timesteps"][i])
    path = export["layers"]
    if exit_ <= len(export["exits"]):
        path = path[: export["exit_after"][exit_ - 1] + 1] + [export["exits"][exit_ - 1]]
    return path, ticks, float(export["exit_decay"])


def simulate(path, spikes, readout_decay, export, bias_every_tick):
    T, depth = len(spikes), len(path)
    source = SpikeSource(data=np.pad(spikes.T.astype(np.int32), ((0, 0), (0, depth))))
    port, neurons = source.s_out, []
    for k, layer in enumerate(path):
        is_readout = k == depth - 1
        bias_mant, bias_exp = split_bias(64 * layer["bias"] / layer["scale"])
        neuron = WinLIF(
            shape=bias_mant.shape,
            du=4095,
            dv=decay_to_dv(readout_decay if is_readout else float(export["beta"])),
            vth=READOUT_THRESHOLD if is_readout else max(1, round(float(export["threshold"]) / layer["scale"])),
            bias_mant=bias_mant,
            bias_exp=bias_exp,
            bias_start=1 if bias_every_tick else k + 2,
            bias_len=ALL_TICKS if bias_every_tick else T,
            reset="hard" if is_readout else str(export["reset"]),
        )
        dense = Dense(weights=layer["w"])
        port.connect(dense.s_in)
        dense.a_out.connect(neuron.a_in)
        port = neuron.s_out
        neurons.append(neuron)
    try:
        source.run(condition=RunSteps(num_steps=T + depth), run_cfg=run_config(neurons))
        return int(np.argmax(neurons[-1].v.get()))
    finally:
        source.stop()


def read_log(stem, export_id):
    records = []
    for path in glob.glob(glob.escape(stem) + "_samples.*.jsonl"):
        with open(path, encoding="utf-8") as f:
            records += [json.loads(line) for line in f]
    return {r["i"]: r["pred"] for r in records if r["export"] == export_id}


def main():
    ap = argparse.ArgumentParser(description="Simulate an exported network in the fixed-point arithmetic of Loihi 2")
    ap.add_argument("export", help="file written by export.py")
    ap.add_argument("--n", type=int, help="number of images (default: all)")
    ap.add_argument("--bias-every-tick", action="store_true", help="do not restrict the biases to the input ticks")
    ap.add_argument("--shard", type=int, default=0, help="simulate only every nshards-th image, starting here")
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    export = load_export(args.export)
    labels, reference = export["labels"], export["golden_pred"]
    n = min(args.n or len(labels), len(labels))
    with open(args.export, "rb") as f:
        export_id = hashlib.sha256(f.read()).hexdigest()
    stem = f"{os.path.splitext(args.export)[0]}_lava_n{n}" + ("_every_tick" if args.bias_every_tick else "")

    done = read_log(stem, export_id)
    for i in range(args.shard, n, args.nshards):
        if i in done:
            continue
        path, ticks, readout_decay = exit_path(export, i)
        pred = simulate(path, export["spikes"][i, :ticks], readout_decay, export, args.bias_every_tick)
        with open(f"{stem}_samples.{args.shard}of{args.nshards}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(i=i, pred=pred, export=export_id)) + "\n")
        print(f"image {i}: predicted {pred}, label {labels[i]}, off-chip {reference[i]}", flush=True)

    done = read_log(stem, export_id)
    if len(done) < n:
        print(f"{len(done)}/{n} images simulated, the remaining shards are missing")
        return
    pred = np.array([done[i] for i in range(n)])
    result = dict(
        n=n,
        accuracy=float((pred == labels[:n]).mean()),
        offchip_accuracy=float((reference[:n] == labels[:n]).mean()),
        agreement=float((pred == reference[:n]).mean()),
    )
    with open(f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"saved {stem}.json: {result}")


if __name__ == "__main__":
    main()
