"""Generate the datasets into data/<name>.npz.

The planar systems and Kuramoto-Sivashinsky are reproduced to about 1e-11. The chaotic attractors are
integrated for 20-400 time units of warm-up before the saved window, so rounding differences between
machines grow to O(1) and the trajectories differ from those used in the paper (statistically they are
the same). To reproduce the paper's numbers exactly, use the released data files instead (README).

    python scripts/generate_data.py                 # all datasets
    python scripts/generate_data.py duffing_dw vdp  # some of them
"""
import sys
import time

from kind import data
from kind.systems import SYSTEMS, TRANSIENT

ALL = {**{k: s for k, s in SYSTEMS.items()}, **{s.name: s for s in TRANSIENT.values()}}

for name in sys.argv[1:] or ALL:
    system = ALL[name]
    t0 = time.time()
    x = data.generate(system)
    data.save(system.name, x, system.dt)
    print(f"{system.name}: {x.shape} in {time.time() - t0:.0f} s")
