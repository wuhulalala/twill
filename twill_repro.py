#!/usr/bin/env python3
"""A compact reproduction of the scheduling core from the Twill paper.

This is not NVIDIA's implementation.  It is a small, auditable model of the
paper's Figures 4 and 6 plus Algorithm 1, intended to reproduce the simplified
Flash Attention schedule from Figure 1 and demonstrate joint SWP/WS search.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from typing import Iterable

from z3 import And, Bool, If, Implies, Not, Optimize, Or, Solver, Sum, is_true, sat


@dataclass(frozen=True)
class Operation:
    name: str
    rrt: dict[str, tuple[int, ...]]
    regs: int = 1
    spill_cost: int = 0
    variable_latency: bool = False
    allowed_warps: tuple[str, ...] | None = None

    @property
    def cycles(self) -> int:
        return max((len(v) for v in self.rrt.values()), default=1)


@dataclass(frozen=True)
class Edge:
    src: str
    dst: str
    delay: int
    iter_delay: int = 0
    blocking: bool = False


@dataclass
class Graph:
    ops: dict[str, Operation]
    edges: list[Edge]


@dataclass
class Machine:
    capacities: dict[str, int]
    warps: tuple[str, ...] = ("w0",)
    reg_limit: int = 999
    variable_latency_warp: str | None = None


@dataclass
class Schedule:
    initiation_interval: int
    length: int
    starts: dict[str, int]
    warp_assignment: dict[str, str] = field(default_factory=dict)


def _exactly_one(s: Solver, xs: Iterable[Bool]) -> None:
    xs = list(xs)
    s.add(Sum([If(x, 1, 0) for x in xs]) == 1)


def _selected_time(model, choices: dict[int, Bool]) -> int:
    for t, var in choices.items():
        if is_true(model.eval(var, model_completion=True)):
            return t
    raise RuntimeError("model did not select a time")


def _selected_warp(model, choices: dict[str, Bool]) -> str:
    for w, var in choices.items():
        if is_true(model.eval(var, model_completion=True)):
            return w
    raise RuntimeError("model did not select a warp")


def solve_modulo(graph: Graph, machine: Machine, ii: int, length: int) -> Schedule | None:
    """Solve the standard modulo scheduling subproblem from Figure 4."""
    s = Optimize()
    op = {
        v: {t: Bool(f"mod_{v}_{t}") for t in range(length)}
        for v in graph.ops
    }

    for v, spec in graph.ops.items():
        legal = [op[v][t] for t in range(length) if t + spec.cycles <= length]
        if not legal:
            return None
        _exactly_one(s, legal)
        for t in range(length):
            if t + spec.cycles > length:
                s.add(Not(op[v][t]))

    for e in graph.edges:
        for tu in range(length):
            for tv in range(length):
                if tv + e.iter_delay * ii < tu + e.delay:
                    s.add(Implies(op[e.src][tu], Not(op[e.dst][tv])))

    for residue in range(ii):
        for resource, cap in machine.capacities.items():
            usage = []
            for v, spec in graph.ops.items():
                table = spec.rrt.get(resource, ())
                for t in range(length):
                    for c, amount in enumerate(table):
                        if amount and (t + c) % ii == residue:
                            usage.append(If(op[v][t], amount, 0))
            s.add(Sum(usage) <= cap)

    s.maximize(
        Sum(
            [If(op[v][t], t, 0) for v in graph.ops for t in range(length)]
        )
    )

    if s.check() != sat:
        return None
    model = s.model()
    starts = {v: _selected_time(model, choices) for v, choices in op.items()}
    return Schedule(ii, length, starts)


def solve_joint_swp_ws(
    graph: Graph,
    machine: Machine,
    seed: Schedule,
    length: int | None = None,
) -> Schedule | None:
    """Solve a bounded joint SWP/WS problem following Figures 4 and 6."""
    ii = seed.initiation_interval
    length = seed.length if length is None else length
    copies = math.ceil(length / ii)
    total_time = (copies - 1) * ii + length

    s = Optimize()
    op = {
        (v, i): {t: Bool(f"op_{v}_{i}_{t}") for t in range(total_time)}
        for v in graph.ops
        for i in range(copies)
    }
    opw = {
        v: {w: Bool(f"opw_{v}_{w}") for w in machine.warps}
        for v in graph.ops
    }

    for v, spec in graph.ops.items():
        for i in range(copies):
            legal = [
                op[(v, i)][t]
                for t in range(total_time)
                if t + spec.cycles <= total_time and 0 <= t - i * ii < length
            ]
            _exactly_one(s, legal)
            for t in range(total_time):
                if t + spec.cycles > total_time or not (0 <= t - i * ii < length):
                    s.add(Not(op[(v, i)][t]))

        for t0 in range(length):
            for i in range(1, copies):
                s.add(Implies(op[(v, 0)][t0], op[(v, i)][t0 + i * ii]))

        _exactly_one(s, opw[v].values())
        if spec.allowed_warps is not None:
            for w in machine.warps:
                if w not in spec.allowed_warps:
                    s.add(Not(opw[v][w]))
        if spec.variable_latency and machine.variable_latency_warp is not None:
            s.add(opw[v][machine.variable_latency_warp])

    for e in graph.edges:
        for i in range(copies):
            j = i + e.iter_delay
            if not 0 <= j < copies:
                continue
            for tu in range(total_time):
                for tv in range(total_time):
                    if tv < tu + e.delay:
                        s.add(Implies(op[(e.src, i)][tu], Not(op[(e.dst, j)][tv])))

    for t in range(total_time):
        for resource, cap in machine.capacities.items():
            usage = []
            for v, spec in graph.ops.items():
                table = spec.rrt.get(resource, ())
                for i in range(copies):
                    for start in range(total_time):
                        for c, amount in enumerate(table):
                            if amount and start + c == t:
                                usage.append(If(op[(v, i)][start], amount, 0))
            s.add(Sum(usage) <= cap)

    # A conservative liveness approximation for the warp constraints:
    # a producer is live from its issue until the last same-copy consumer issue.
    for t in range(total_time):
        for w in machine.warps:
            regs = []
            for v, spec in graph.ops.items():
                uses = [e for e in graph.edges if e.src == v]
                if not uses:
                    continue
                for i in range(copies):
                    live_terms = []
                    for start in range(total_time):
                        consumers_after = []
                        for e in uses:
                            j = i + e.iter_delay
                            if not 0 <= j < copies:
                                continue
                            for consume_t in range(t, total_time):
                                consumers_after.append(op[(e.dst, j)][consume_t])
                        if consumers_after:
                            live_terms.append(
                                And(op[(v, i)][start], start <= t, Or(consumers_after))
                            )
                    if live_terms:
                        regs.append(If(And(opw[v][w], Or(live_terms)), spec.regs, 0))
            s.add(Sum(regs) <= machine.reg_limit)

    for e in graph.edges:
        src_spec = graph.ops[e.src]
        if src_spec.spill_cost <= 0:
            continue
        for i in range(copies):
            j = i + e.iter_delay
            if not 0 <= j < copies:
                continue
            for tu in range(total_time):
                for tv in range(total_time):
                    for wu in machine.warps:
                        for wv in machine.warps:
                            if wu == wv:
                                continue
                            if tu + e.delay <= tv < tu + e.delay + src_spec.spill_cost:
                                s.add(
                                    Implies(
                                        And(op[(e.src, i)][tu], opw[e.src][wu], opw[e.dst][wv]),
                                        Not(op[(e.dst, j)][tv]),
                                    )
                                )

    for e in graph.edges:
        if not e.blocking:
            continue
        for i in range(copies):
            j = i + e.iter_delay
            if not 0 <= j < copies:
                continue
            for tv in range(total_time):
                for w in machine.warps:
                    blockers = [op[(e.dst, j)][tv], opw[e.dst][w]]
                    for other, spec in graph.ops.items():
                        if other == e.dst:
                            continue
                        for oi in range(copies):
                            for ot in range(max(0, tv - spec.cycles + 1), tv + 1):
                                s.add(
                                    Implies(
                                        And(*blockers),
                                        Not(And(op[(other, oi)][ot], opw[other][w])),
                                    )
                                )

    s.maximize(
        Sum(
            [
                If(op[(v, 0)][t], t, 0)
                for v in graph.ops
                for t in range(total_time)
            ]
        )
    )

    if s.check() != sat:
        return None
    model = s.model()
    starts = {v: _selected_time(model, op[(v, 0)]) for v in graph.ops}
    warps = {v: _selected_warp(model, opw[v]) for v in graph.ops}
    return Schedule(ii, length, starts, warps)


def twill_search(
    graph: Graph,
    machine: Machine,
    max_ii: int = 8,
    max_len: int = 16,
) -> Schedule:
    """Algorithm 1: monotone search over II, then bounded length."""
    for ii in range(1, max_ii + 1):
        for length in range(1, max_len + 1):
            seed = solve_modulo(graph, machine, ii, length)
            if seed is None:
                continue
            limit = math.ceil(length / ii)
            trial_len = length
            while trial_len <= max_len and math.ceil(trial_len / ii) == limit:
                joint = solve_joint_swp_ws(graph, machine, seed, trial_len)
                if joint is not None:
                    return joint
                trial_len += 1
            break
    raise RuntimeError("no schedule found within search bounds")


def simplified_flash_attention() -> tuple[Graph, Machine]:
    graph = Graph(
        ops={
            "S": Operation("S", {"TC": (1,)}, regs=1, allowed_warps=("tc_warp",)),
            "P": Operation(
                "P",
                {"SFU": (1,)},
                regs=1,
                variable_latency=True,
                allowed_warps=("sfu_warp",),
            ),
            "O": Operation("O", {"TC": (1,)}, regs=1, allowed_warps=("tc_warp",)),
        },
        edges=[
            Edge("S", "P", delay=1),
            Edge("P", "O", delay=1),
            Edge("O", "O", delay=1, iter_delay=1),
        ],
    )
    machine = Machine(
        capacities={"TC": 1, "SFU": 1},
        warps=("tc_warp", "sfu_warp"),
        reg_limit=4,
        variable_latency_warp="sfu_warp",
    )
    return graph, machine


def warp_pressure_example() -> tuple[Graph, Machine]:
    graph = Graph(
        ops={
            "load": Operation("load", {"TMA": (1,)}, regs=1, spill_cost=1),
            "gemm": Operation("gemm", {"TC": (1, 1)}, regs=2, spill_cost=1),
            "softmax": Operation(
                "softmax", {"SFU": (1, 1)}, regs=2, spill_cost=1, variable_latency=True
            ),
            "store": Operation("store", {"TMA": (1,)}, regs=1),
        },
        edges=[
            Edge("load", "gemm", delay=1, blocking=True),
            Edge("gemm", "softmax", delay=2),
            Edge("softmax", "store", delay=2, blocking=True),
            Edge("store", "store", delay=1, iter_delay=1),
        ],
    )
    machine = Machine(
        capacities={"TMA": 1, "TC": 1, "SFU": 1},
        warps=("producer", "compute", "variable"),
        reg_limit=3,
        variable_latency_warp="variable",
    )
    return graph, machine


def print_schedule(graph: Graph, schedule: Schedule) -> None:
    print(f"II = {schedule.initiation_interval}")
    print(f"L  = {schedule.length}")
    print("Modulo schedule M:")
    for name, t in sorted(schedule.starts.items(), key=lambda kv: (kv[1], kv[0])):
        suffix = ""
        if schedule.warp_assignment:
            suffix = f"  warp={schedule.warp_assignment[name]}"
        print(f"  {name:8s} @ {t}{suffix}")

    copies = math.ceil(schedule.length / schedule.initiation_interval)
    total = (copies - 1) * schedule.initiation_interval + schedule.length
    print("\nOne expanded prologue/steady/epilogue instance:")
    for t in range(total):
        issued = []
        for i in range(copies):
            for name, start in schedule.starts.items():
                if start + i * schedule.initiation_interval == t:
                    issued.append(f"{name}{i}")
        if issued:
            print(f"  cycle {t:2d}: {', '.join(sorted(issued))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--example",
        choices=("flash", "warp-pressure"),
        default="flash",
        help="example dependence graph to schedule",
    )
    args = parser.parse_args()

    if args.example == "flash":
        graph, machine = simplified_flash_attention()
    else:
        graph, machine = warp_pressure_example()

    schedule = twill_search(graph, machine)
    print_schedule(graph, schedule)


if __name__ == "__main__":
    main()
