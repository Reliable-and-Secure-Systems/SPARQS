import numpy as np
from lava.magma.core.decorator import implements, requires, tag
from lava.magma.core.model.py.ports import PyOutPort
from lava.magma.core.model.py.type import LavaPyType
from lava.magma.core.resources import CPU
from lava.magma.core.run_configs import Loihi2SimCfg
from lava.magma.core.sync.protocols.loihi_protocol import LoihiProtocol
from lava.proc.lif.models import AbstractPyLifModelFixed
from lava.proc.lif.process import LIF


class WinLIF(LIF):
    def __init__(self, *, bias_start, bias_len, reset, **lif_params):
        super().__init__(**lif_params)
        self.proc_params["bias_start"] = int(bias_start)
        self.proc_params["bias_len"] = int(bias_len)
        self.proc_params["reset"] = reset


@implements(proc=WinLIF, protocol=LoihiProtocol)
@requires(CPU)
@tag("bit_accurate_loihi", "fixed_pt")
class PyWinLifModelBitAcc(AbstractPyLifModelFixed):
    s_out: PyOutPort = LavaPyType(PyOutPort.VEC_DENSE, np.int32, precision=24)
    vth: int = LavaPyType(int, np.int32, precision=17)

    def __init__(self, proc_params):
        super().__init__(proc_params)
        self.effective_vth = 0
        self.bias_start = proc_params["bias_start"]
        self.bias_end = proc_params["bias_start"] + proc_params["bias_len"]
        self.subtract = proc_params["reset"] == "subtract"

    def scale_threshold(self):
        self.effective_vth = np.left_shift(self.vth, self.vth_shift)
        self.isthrscaled = True

    def scale_bias(self):
        super().scale_bias()
        if not self.bias_start <= self.time_step < self.bias_end:
            self.effective_bias = np.zeros_like(self.effective_bias)

    def spiking_activation(self):
        return self.v > self.effective_vth

    def reset_voltage(self, spike_vector):
        if self.subtract:
            self.v[spike_vector] = self.v[spike_vector] - self.effective_vth
        else:
            self.v[spike_vector] = 0


def run_config(neurons):
    return Loihi2SimCfg(
        select_tag="fixed_pt", exception_proc_model_map={neuron: PyWinLifModelBitAcc for neuron in neurons}
    )
