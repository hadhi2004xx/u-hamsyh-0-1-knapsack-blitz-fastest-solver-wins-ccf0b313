# 0/1 Knapsack Blitz: Fastest Solver Wins

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hadhi2004xx/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/hadhi2004xx/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in pure Python 3.13 (standard library only), built
for the [make.fun competition](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

## How it works

`main.py` reads a batch of cases from `/input/<id>.in` and writes one optimal
value per case to `/output/<id>.out`. For each case it picks the cheapest
exact method for that case's shape:

- Drop items heavier than the capacity and zero-value items.
- If every usable item fits, the answer is their total value.
- Per-weight cap: for each weight `w`, keep only the `floor(W/w)`
  highest-value items of that weight.
- Lagrangian core reduction: sort by value density, take the Dantzig
  fractional bound and a greedy lower bound, and fix items in or out exactly
  when their reduced profit against the break item exceeds the gap.
- Then one of three exact solvers for the remaining core: bit-packed SWAR
  DP over capacities, bit-packed SWAR DP over values, or Pareto
  meet-in-the-middle for small `n` with huge capacities and values.

The SWAR DPs pack one lane per capacity (or value) into a single Python int
and update all lanes with a handful of big-int ops per item, instead of a
Python loop over every cell.

## Run it locally

```sh
mkdir -p /tmp/in /tmp/out
cp <case>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3.13 main.py
cat /tmp/out/<case>.out
```

## Verification

- All four public examples in the kit match their references.
- Checked against brute force on thousands of small random cases, against
  textbook DP on hundreds of larger cases, and against independent value-DP
  and meet-in-the-middle references for the value and MITM shapes.
- Deterministic: repeated runs write byte-identical outputs.
