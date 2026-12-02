# 0087 — Interference-free traffic control arm

Date: 2026-11-22
Status: user-requested implementation scope; verification is reported separately.

Adds one comparison arm that reproduces the transport model of a travel-time
matrix on the grid floor: vehicles drive shortest paths and do not interfere.
It exists so that an experiment can measure what the collision rule changes, by
running the same worlds with and without it.

ADR 0017 and ADR 0020 have the simulator reject conflicting moves, which the
implementation does for every move into an occupied cell and every swap, and ADR
0020 requires a vehicle that is not served to leave a port cell. ADR 0017 also
replaced the earlier module switches "that could imply free transport" with
explicit cases. This record keeps both rules for every traffic rule and
supersedes them for this arm only. It does not restore ADR 0021's
travel-time-matrix runtime, which was removed with the code that carried it.

## Selection

The arm is the traffic component `smartsom.traffic.free_mover.create_mover`,
selected like any other mover through `traffic.mover.target`. The scenario, the
factory design and the algorithm file format are unchanged, so existing files
keep their digests.

The mover declares `shared_cells = True`. Wherever a mover is attached to a
simulator, `smartsom.traffic.bind_mover` copies that declaration to
`ProductionSimulator.shared_cells`, which is `False` otherwise. Only the exact
value `True` switches it. With it the physical step carries out every legal move,
several vehicles may stand on one cell, and two vehicles may swap cells. A move
into a wall, a machine or a buffer is still illegal.

## What the arm changes and what it keeps

A vehicle takes one step per tick towards the nearest port of its destination
along a shortest path of the factory's road cells. Travel time between two
places is therefore the shortest-path length, the entry a travel-time matrix
built from the same floor would hold. Ties between equally short steps go to the
smaller cell, without random numbers.

Everything else is the grid contract: loading and unloading take the same ticks,
buffers keep their capacities and reservations, and the dispatcher and machine
decisions see the same candidates. Because vehicles share cells, several can be
served on one port cell in the same tick, so a port has no queue. ADR 0021
admitted one service per port at a time; this arm does not, because the purpose
is the model with no vehicle interference at all.

By default a vehicle moves only while its destination can serve it now, the rule
the grid movers follow. The arm then differs from a grid mover in four ways, and
a comparison measures their sum: vehicles do not block each other; a port has no
queue; a vehicle that is not served stays on a port instead of leaving it; and
every vehicle takes the nearest port of its destination, where PIBT may send a
later vehicle to a farther port that no other has chosen. The parameter
`approach_early: true` makes a vehicle set off as soon as it has a destination
and wait on the port, the usual behaviour of a travel-time model. It must be a
boolean.

## Limits

The arm is a control for comparisons, not a traffic rule for a factory, and a
result obtained with it is not a result about the simulated floor. Every report
that uses it names it. Public facts, observations and the format of recorded
events are unchanged. Playback of a recording made with the arm has not been
checked, and `smartsom.trace.base.positions_at`, which rebuilds positions from a
sparse trace, rejects vehicles on one cell and so does not accept such a trace.

Tests cover the contract and selection, shortest-path arrival through another
vehicle, waiting, the option, the physics with and without the declaration, a
full episode, and the centralized environment. They establish engineering
behaviour only.
