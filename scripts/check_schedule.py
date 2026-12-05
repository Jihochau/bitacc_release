"""Check the issued command trace of a pipelined BitAcc run against its dependencies.

Inputs: the generator's input trace (trace_out.trace, with resource masks), the
Ramulator command trace (trace_out.ch0), and the Ramulator timing file (trace_out.yaml).

Checks
  1. Resource exclusivity: two commands that occupy a common resource (bank-level PEs,
     DIMM-level PE + bus) never overlap in time. A command without a declared
     occupancy occupies, for its fixed timing, the resources it waits for.
  2. Table tiles: every projection fetch issues after the table tile it reads has
     been completely broadcast.
  3. Attention chunks: the transfer of chunk k issues after the bank-level PEs finish
     its partial scores; the context computation of chunk k issues after its
     probabilities are broadcast; PV_XFER issues after the last context chunk.
"""
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
ALL = 3
ROW_COMMANDS = {"ACT", "ACTAB", "PRE", "PREA", "REFab", "RFMab", "PREab", "PREsb", "ACTSB"}

timings = {}
for line in (run / "trace_out.yaml").read_text(encoding="utf-8").splitlines():
    m = re.match(r"\s*(n[A-Z_0-9]+):\s*(\d+)\s*$", line)
    if m:
        timings[m.group(1)] = int(m.group(2))

inputs = []
for line in (run / "trace_out.trace").read_text(encoding="utf-8").splitlines():
    f = line.split()
    if not f:
        continue
    occ = int(f[7]) if len(f) in (8, 10) else 0
    uses, waits = (int(f[8]), int(f[9])) if len(f) == 10 else (ALL, ALL)
    inputs.append((f[0], occ, uses, waits))

issued = []
with (run / "trace_out.ch0").open(encoding="utf-8") as handle:
    for line in handle:
        parts = [p.strip() for p in line.split(",")]
        issued.append((int(parts[0]), parts[1]))

# Align the issued commands with the input trace (FIFO order; row commands are extra).
schedule = []  # (issue, end, resources, name)
i = 0
for clk, name in issued:
    if i < len(inputs) and name == inputs[i][0]:
        cmd, occ, uses, waits = inputs[i]
        if occ > 0:
            dur, res = occ, uses
        else:
            dur, res = timings.get("n" + cmd, 1), waits
        schedule.append((clk, clk + dur, res, cmd))
        i += 1
    elif name in ROW_COMMANDS:
        continue
    else:
        raise SystemExit(f"alignment failed at cycle {clk}: issued {name}, expected {inputs[i][0]}")
assert i == len(inputs), (i, len(inputs))

errors = []
busy = {1: (0, ""), 2: (0, "")}
for start, end, res, name in schedule:
    for r in (1, 2):
        if res & r:
            if start < busy[r][0]:
                errors.append(f"resource {r}: {name}@{start} overlaps {busy[r][1]} (busy until {busy[r][0]})")
            if end > busy[r][0]:
                busy[r] = (end, f"{name}@{start}")

# Table tiles: count tiles per stage; a stage ends at the first command that is neither
# a table tile nor a projection fetch.
tile_ends = []
pending_tiles = 0
checked_fetches = 0
qkt, xfer, bcast, pv = [], [], [], []
for (start, end, res, name), (_, occ, uses, waits) in zip(schedule, inputs):
    if name == "ALL_BANK_LUT_LOAD":
        tile_ends.append(end)
    elif name == "ALL_BANK_BITLINEAR":
        # Overlapped tiles (waits=1) read the tile before the last one issued;
        # the fetches of the last tile (waits=3) read the last one.
        tile = len(tile_ends) - 2 if waits == 1 else len(tile_ends) - 1
        if tile < 0 or start < tile_ends[tile]:
            errors.append(f"fetch@{start} before its table tile completed")
        checked_fetches += 1
    else:
        tile_ends = []
    if name == "ALL_BANK_RD_K_V_CACHE":
        qkt, xfer, bcast, pv = [], [], [], []
    elif name == "ALL_BANK_QKT":
        qkt.append(end)
    elif name == "QKT_XFER":
        k = len(xfer)
        if start < qkt[k]:
            errors.append(f"QKT_XFER@{start} before scores of chunk {k}")
        xfer.append(end)
    elif name == "POST_SCORE_BCAST":
        bcast.append(end)
    elif name == "ALL_BANK_PV":
        k = len(pv)
        if start < bcast[k]:
            errors.append(f"PV@{start} before probabilities of chunk {k}")
        pv.append(end)
    elif name == "PV_XFER":
        if start < pv[-1]:
            errors.append(f"PV_XFER@{start} before the last context chunk")

print(f"{run.name}: {len(schedule)} commands, {checked_fetches} projection fetches checked, "
      f"final issue {schedule[-1][0]}, {len(errors)} violations")
for e in errors[:20]:
    print("  ", e)
sys.exit(1 if errors else 0)
