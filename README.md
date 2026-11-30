# livefold

*live + fold — incremental folds over a mutable sequence.*
*("live" as in "live broadcast" — rhymes with "five", not "give".)*

[![Build Status](https://github.com/danielenricocahall/livefold/actions/workflows/ci.yaml/badge.svg)](https://github.com/danielenricocahall/livefold/actions/workflows/ci.yaml)
[![Supported Versions](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](https://github.com/danielenricocahall/livefold/blob/main/pyproject.toml)
[![license](https://img.shields.io/github/license/danielenricocahall/livefold.svg)](https://github.com/danielenricocahall/livefold/blob/main/LICENSE)

> A primitive for online sequential aggregation in Python.
> Maintain a mutable sequence; query exact aggregates over any range
> in **O(√n)**; plug in any associative reducer (any monoid).

## When to reach for it

| Need | Use |
|---|---|
| Immutable series, range aggregates | Prefix sums |
| Frequent point updates, log-time queries | Segment tree / Fenwick tree |
| Fixed-width rolling windows | `pandas.rolling()` / `polars.rolling()` |
| **Mutable series, arbitrary range queries, multi-fold** | **livefold** |

Common shapes: request latencies, sensor readings, trade prices, telemetry events.

## Quickstart

```bash
pip install livefold
```

```python
from livefold import LiveFold

lf = LiveFold([1, 2, 3, 4, 5, 6], folds={"sum": sum, "max": max, "min": min})

lf.append(7)
lf.query(0, 5)
# → {"sum": 21, "max": 6, "min": 1}

# Mutate freely; aggregates stay current
lf[2] = -1
lf.query(2, 5)
# → {"sum": 9, "max": 6, "min": -1}
```

## Performance

![Query latency vs collection size](https://raw.githubusercontent.com/danielenricocahall/livefold/main/benchmarks/plots/query_latency.png)

At n = 10⁷, `livefold`'s median range query is **69 µs vs naive Python's 29 ms** (~400× faster), and median append cost is **~2 µs across all n** while every other backend with a competitive query path (numpy, pandas) degrades linearly on *every* append. livefold's amortized append is O(√n) — boundary-crossing rebuilds are rare (~one per √n appends) but real — so the median characterizes typical streaming latency, not the rare rebuild spike.

Full methodology, append benchmarks, comparison against four backends, and the reproduction script: [`benchmarks/`](https://github.com/danielenricocahall/livefold/tree/main/benchmarks).

## Examples

Two runnable Streamlit demos in [`examples/`](https://github.com/danielenricocahall/livefold/tree/main/examples):

- **[`system_metrics/`](https://github.com/danielenricocahall/livefold/tree/main/examples/system_metrics)** — live `psutil`-driven CPU/memory dashboard with arbitrary-range aggregate queries. Runs entirely offline.
- **[`crypto_ticks/`](https://github.com/danielenricocahall/livefold/tree/main/examples/crypto_ticks)** — synthetic BTC/USD tick stream with high/low/avg-price queries. Includes a drop-in recipe for real Binance ticks.


## API

```python
LiveFold(data: Iterable, folds: dict[str, Callable])
```

| Member | Returns | Notes |
|---|---|---|
| `lf.append(x)` | `None` | Amortized O(√n); worst-case O(n) on perfect-square crossings |
| `lf.query(left, right)` | `dict[str, Any]` | O(√n); inclusive bounds |
| `lf.blocks` | `list[list]` | Underlying √n-sized blocks |
| `lf.folded_values` | `dict[str, list]` | Per-fold, per-block aggregates |
| `lf.insert / pop / extend / remove / sort / ...` | — | Standard `list` methods; blocks and folds updated in place |

`LiveFold` subclasses `list`, so it's a drop-in for any code that expected a plain list — until you start calling `query`.

## Time-indexed queries: `TimeIndexedLiveFold`

For monotonic streams where you want to query by *time* instead of *index*, `TimeIndexedLiveFold` carries a parallel timestamp per element and exposes `query_time_range` — still O(√n).

```python
from livefold import TimeIndexedLiveFold

lf = TimeIndexedLiveFold(
    [1, 2, 3],
    folds={"sum": sum, "max": max},
    timestamps=[1.0, 2.0, 3.0],
)
lf.append(4, timestamp=4.0)
lf.append(5, timestamp=5.0)

lf.query_time_range(2.0, 4.0)
# → {"sum": 9, "max": 4}
```

If you omit `timestamps` / `timestamp`, `time.time()` is used by default. The class is generic over the timestamp type — anything orderable works (`float`, `int`, `datetime`, ...). Pass explicit timestamps for any non-`float` type:

```python
from datetime import datetime
from livefold import TimeIndexedLiveFold

lf = TimeIndexedLiveFold[datetime](
    [1, 2, 3],
    folds={"sum": sum},
    timestamps=[datetime(2025, 1, 1), datetime(2025, 6, 1), datetime(2026, 1, 1)],
)
lf.query_time_range(datetime(2025, 5, 1), datetime(2026, 6, 1))
# → {"sum": 5}
```

`TimeIndexedLiveFold` is **append-only by design**. Operations that would break time ordering raise `MonotonicityError`:

- `insert`, `sort`, `reverse` — would break the ordering invariant
- slice `__setitem__`, slice `__delitem__` — would desync data and timestamps
- `append` / `extend` with a timestamp earlier than the last stored one
- `+` / `+=` with anything other than another `TimeIndexedLiveFold` (use `extend(values, timestamps=...)` instead)

Integer indexing (`lf[i] = x`, `del lf[i]`), `pop`, `remove`, and `clear` work normally and keep the parallel timestamp list in sync. `+` and `+=` between two `TimeIndexedLiveFold` instances concatenate timestamps and re-check monotonicity.

## How it works

![Query animation](https://raw.githubusercontent.com/danielenricocahall/livefold/main/assets/query_animation.gif)

`LiveFold` splits its underlying list into ⌊√n⌋ blocks of size √n, precomputes the configured folds for each block, and updates them incrementally on mutation. A `query(left, right)` walks at most two partial blocks plus the precomputed folds for whole-block spans in between — touching roughly 2√n elements per fold regardless of n. Mo's algorithm with mutability and a dict-shaped output.

![Append re-block animation](https://raw.githubusercontent.com/danielenricocahall/livefold/main/assets/resize_animation.gif)

`append` is **amortized O(√n)**. Most appends just push onto the last block at O(1), but each time `n` crosses a perfect square, `block_size = isqrt(n)` increments and the whole structure re-blocks — an O(n) cost. The gap between consecutive perfect squares is `2k + 1` (linear in `k = √n`, not geometric), so over `n` appends total rebuild work sums to Σ_{k=1}^{√n} O(k²) = O(n^(3/2)) — i.e. O(√n) per append amortized. Boundary crossings happen only ~once per √n appends, though, so the *median* append latency stays in the low µs range across all `n` (this is what the benchmarks show); the asymptotic only shows up in mean or total cost.

`TimeIndexedLiveFold` layers a parallel monotonically non-decreasing timestamp list on top. `query_time_range(start, end)` calls `bisect_left`/`bisect_right` to map timestamps to indices in O(log n), then routes through the same √n-decomposed query path — so overall query cost stays O(√n).

For the full derivation, complexity analysis, and other implementation details, see the [corresponding blog post](https://dannycahall.substack.com/p/square-root-decomposition-made-mutable).

## Built-in monoids: `livefold.monoids`

`sum`, `min`, `max`, `math.prod`, `all`, `any`, and `"".join` are already fold-shaped — pass them straight in. Everything else lives in `livefold.monoids`:

```python
from livefold import LiveFold
from livefold.monoids import Mean, StdDev, MinMax, TopK, Histogram

lf = LiveFold(
    [12, 40, 7, 23, 91, 4, 56, 18, 33],
    folds={
        "mean": Mean(),
        "stddev": StdDev(),
        "extremes": MinMax(),
        "top3": TopK(3),
    },
)

lf.query(0, 8)
# → {"mean": 31.55…, "stddev": 26.25…, "extremes": MinMaxResult(minimum=4, maximum=91), "top3": (91, 56, 40)}

lf.append(77)
lf.query(4, 9)["mean"]
# → 46.5
```

| Monoid | Result | Notes |
|---|---|---|
| `Count()` | `int` | What `len` can't do — see the contract below |
| `Mean()` | `float` | Also carries `.total` / `.count` |
| `Variance(ddof=0)` | `float` | `ddof=1` for the sample variance |
| `StdDev(ddof=0)` | `float` | Same state, square-rooted |
| `MinMax()` | `.minimum`, `.maximum`, `.span` | One pass instead of two folds |
| `TopK(k, key=None)` / `BottomK(k)` | `tuple`, best first | `O(k·√n)` memory |
| `Distinct()` | `frozenset` | Exact, so unbounded in cardinality |
| `Histogram()` | `Counter` | Frequency per label |
| `First()` / `Last()` | element | Order-dependent |
| `GCD()` / `LCM()` | `int` | |
| `BitwiseAnd()` / `BitwiseOr()` / `BitwiseXor()` | `int` | |
| `MaxSubarraySum()` | `.best` | Largest contiguous sum (Kadane) |
| `MaxDrawdown()` | `.drawdown` | Largest peak-to-trough drop |
| `BinaryOpMonoid(op, identity=...)` | element | Wrap any associative operator |

Each monoid folds a run of elements or accumulators in bulk with C-level builtins where it can, but still pays for telling the two apart and for building its richer state — a median range query at n = 10⁶ is ~30 µs for `Mean()` and ~100 µs for `StdDev()` against ~7 µs for `sum`. `Histogram()` is the outlier at ~500 µs, since it merges a `Counter` per block. The O(√n) scaling is unchanged; where a builtin covers the aggregate, prefer it.

Results subclass the type of the answer wherever one exists, so `query` output reads naturally — `lf.query(0, 8)["mean"]` is a real `float` you can compare and do arithmetic with, which also happens to carry the running total and count needed for the next merge.

### Aggregates that need more state than their answer

Rule 3 of the contract below rules out a plain-callable mean: the running state is a `(total, count)` pair, not a number. `Monoid` splits a fold into an `empty` identity, a `lift` from element to accumulator, and an associative `combine` of two accumulators, then dispatches per item — so one call handles raw elements, stored accumulators, or the mix of both that `LiveFold` produces when topping up a partial block.

```python
from livefold.monoids import Monoid

class SumOfSquaresResult(float):
    __slots__ = ()

class SumOfSquares(Monoid):
    result_type = SumOfSquaresResult          # must not match a raw element

    def empty(self):
        return SumOfSquaresResult(0.0)

    def lift(self, element):
        return SumOfSquaresResult(float(element) ** 2)

    def combine(self, left, right):
        return SumOfSquaresResult(left + right)

LiveFold([1, 2, 3, 4, 5, 6, 7, 8, 9], folds={"sq": SumOfSquares()}).query(0, 8)
# → {"sq": 285.0}
```

The same three methods are all a mergeable sketch needs — t-digest, HyperLogLog, Count-Min — to become an O(√n) range query.

`lift` and `combine` run once per item in Python. When that matters, optionally override `lift_many(elements)` and `combine_many(accumulators)` — each receives a non-empty run and returns one accumulator — to fold in bulk:

```python
class SumOfSquares(Monoid):
    ...
    def lift_many(self, elements):
        return SumOfSquaresResult(math.sumprod(elements, elements))

    def combine_many(self, accumulators):
        return SumOfSquaresResult(math.fsum(accumulators))
```

## Fold contract

A fold is a single-argument callable `fn(items) -> result` that:

1. Accepts an **iterable** of elements (or, when called internally to combine block results, an iterable of prior fold results) and returns a single value.
2. Is **associative**: `fn([fn([a, b]), fn([c, d])]) == fn([a, b, c, d])`. This lets `query` combine precomputed block-level folds with the partial folds at each end.
3. Returns a value of the same shape it accepts as elements — i.e., feeding the result back through `fn` together with other results must work. `len` is a common-but-broken choice: it returns an `int` regardless of input shape, so `len([len(block_a), len(block_b)])` gives `2`, not the total element count.

Examples that satisfy the contract: `sum`, `max`, `min`, `math.prod`, `all`, `any`, `"".join`, and any mergeable sketch (t-digest, HyperLogLog, Count-Min, Welford) wrapped in a fold-shaped callable. Commutativity is *not* required — string concatenation, matrix multiplication, and other ordered monoids work too.

Aggregates whose running state is a different shape from their elements — mean, variance, top-k — can't be plain callables, but they are still perfectly good monoids. `Monoid` in [`livefold.monoids`](#built-in-monoids-livefoldmonoids) carries that extra state for you.

## Constraints

- **Not thread-safe.** Single-process, single-thread workloads only.

## Contributing

See [CONTRIBUTING.md](https://github.com/danielenricocahall/livefold/blob/main/CONTRIBUTING.md).
