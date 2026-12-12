# Repro-check results from two Apple M5 Pro Macs

Results of `repro/README.md` on branch `experiment/repro-check` (commit
`7bb9696`), run unchanged on two machines. Each JSON is the output of
`repro/collect.py <label>`; each `collect-*.txt` is the comparison it printed.
The JSON files contain no host or user names.

| Label | Machine | Run |
|---|---|---|
| `m5pro-mini` | Mac mini, Apple M5 Pro, 24 GB | 2026-12-10, layer 1 through layer 3 |
| `m5pro-mbp` | MacBook Pro, Apple M5 Pro, 24 GB | 2026-12-11, layer 1 through layer 3 |

Both machines: torch 2.14.0 with 5 threads; the MacBook ran macOS 26.6.2 and
Python 3.12.13, the Mac mini macOS 27.2.1 and Python 3.12.16. Both used
`uv sync --frozen` with the README extras.

## Result against `mac-m5.json`

| Check | `m5pro-mini` | `m5pro-mbp` |
|---|---|---|
| (a) fixture | 30/30 worlds bit-identical | 30/30 worlds bit-identical |
| (b) training, seeds 101/102/103 | identical through all 2000 episodes | identical through all 2000 episodes |
| scientific / implementation sha256 | same | same |
| (c) tests and transfer tardiness | identical | identical |

Against `server.json` both Macs first differ at episode 5, 7 and 9 for seeds
101, 102 and 103, with the same scientific and implementation digests.

## Note on the `m5pro-mbp` run

On the MacBook the resource guard stopped seed 103 at episode 658 and seed 102
at episode 1370 (`host_available` 8.32 and 8.57 GB, below the 8 GiB limit).
Seed 101 had finished. Both seeds were resumed from their last committed
checkpoint with `smartsom retry <run>/k2-agv6-default --all` and the README
arguments. After the resume all three seeds remained identical to `mac-m5`
through 2000 episodes, so the retry did not change the trajectory.
