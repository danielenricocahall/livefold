"""Ready-made monoids for use as :class:`~livefold.LiveFold` folds.

A plain callable works as a fold only when its output has the same shape as its
input -- ``sum``, ``min``, ``max``, ``math.prod`` all qualify. Aggregates like
mean, variance, or top-k do not: their output (a running total and count, say)
is a different shape from the elements they consume.

:class:`Monoid` closes that gap. It splits a fold into three parts -- an
``empty`` identity, a ``lift`` from element to accumulator, and an associative
``combine`` of two accumulators -- and dispatches per item, so a single call can
take raw elements, previously folded accumulators, or (as ``LiveFold`` does when
topping up a partial block) a mix of both.

Accumulators subclass the type of the answer they carry wherever one exists, so
query results read naturally::

    from livefold import LiveFold
    from livefold.monoids import Mean, StdDev, TopK

    lf = LiveFold(
        [1, 2, 3, 4, 5, 6],
        folds={"mean": Mean(), "stddev": StdDev(), "top2": TopK(2)},
    )
    lf.query(0, 5)
    # -> {"mean": 3.5, "stddev": 1.707..., "top2": (6, 5)}

``mean`` there is a real ``float`` that also carries ``.total`` and ``.count``
for the next merge.

Folds already covered by the standard library need nothing from this module:
use ``sum``, ``min``, ``max``, ``math.prod``, ``all``, ``any``, or ``"".join``
directly.
"""

import heapq
import math
from abc import ABC, abstractmethod
from collections import Counter
from functools import reduce
from itertools import chain
from operator import and_, or_, xor
from typing import Any, Callable, Generic, Iterable, NamedTuple, TypeVar

__all__ = [
    "Monoid",
    "BinaryOpMonoid",
    "BitwiseAnd",
    "BitwiseOr",
    "BitwiseXor",
    "BottomK",
    "Count",
    "Distinct",
    "First",
    "GCD",
    "Histogram",
    "LCM",
    "Last",
    "MaxDrawdown",
    "MaxSubarraySum",
    "Mean",
    "MinMax",
    "StdDev",
    "TopK",
    "Variance",
]

E = TypeVar("E")
A = TypeVar("A")

_MISSING = object()


class Monoid(ABC, Generic[E, A]):
    """An associative fold whose accumulator may differ from its element type.

    Subclasses supply :meth:`empty`, :meth:`lift`, and :meth:`combine`, and set
    ``result_type`` to the accumulator class. ``__call__`` walks the iterable
    once, lifting anything that is not already an accumulator, so the same
    instance handles every way ``LiveFold`` invokes a fold: over a raw block,
    over stored per-block accumulators, or over an accumulator followed by the
    raw elements appended after it.

    ``combine`` must be associative -- ``combine(a, combine(b, c))`` and
    ``combine(combine(a, b), c)`` must agree -- but need not be commutative;
    ``LiveFold`` always merges in left-to-right order.

    ``result_type`` must be a type no raw element can be an instance of, or
    elements will be mistaken for accumulators and never lifted. Deriving it
    from the type of the answer -- ``class CountResult(int)`` rather than
    ``int`` -- keeps results readable while staying distinguishable.

    :meth:`empty` may return ``None`` for a monoid with no identity element
    (``MinMax`` over arbitrary orderable values, for instance). ``__call__``
    then adopts the first lifted item instead of combining into it, and returns
    ``None`` for an empty iterable.
    """

    result_type: type

    @abstractmethod
    def empty(self) -> A | None:
        """Return the identity accumulator, or ``None`` if there is none."""

    @abstractmethod
    def lift(self, element: E) -> A:
        """Return the accumulator for a single element."""

    @abstractmethod
    def combine(self, left: A, right: A) -> A:
        """Merge two accumulators, ``left`` preceding ``right``."""

    def __call__(self, items: Iterable[E | A]) -> A | None:
        result_type = self.result_type
        accumulator = self.empty()
        for item in items:
            lifted = item if isinstance(item, result_type) else self.lift(item)
            accumulator = (
                lifted if accumulator is None else self.combine(accumulator, lifted)
            )
        return accumulator

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class BinaryOpMonoid(Monoid[E, E]):
    """Monoid over a binary operator whose result type matches its elements.

    No lifting is needed, so the fold is a plain ``reduce``. Use it to wrap an
    operator that is already a monoid but is not shaped like a fold::

        LiveFold(data, folds={"gcd": BinaryOpMonoid(math.gcd, identity=0)})

    Omit ``identity`` for an operator that has none; the fold then returns
    ``None`` for an empty iterable.
    """

    result_type = object

    def __init__(self, op: Callable[[E, E], E], identity: Any = _MISSING):
        self.op = op
        self.identity = identity

    def empty(self):
        return None if self.identity is _MISSING else self.identity

    def lift(self, element):
        return element

    def combine(self, left, right):
        return self.op(left, right)

    def __call__(self, items):
        if self.identity is _MISSING:
            iterator = iter(items)
            accumulator = next(iterator, _MISSING)
            if accumulator is _MISSING:
                return None
            for item in iterator:
                accumulator = self.op(accumulator, item)
            return accumulator
        return reduce(self.op, items, self.identity)

    def __repr__(self) -> str:
        identity = "" if self.identity is _MISSING else f", identity={self.identity!r}"
        return f"{type(self).__name__}({self.op!r}{identity})"


class GCD(BinaryOpMonoid):
    """Greatest common divisor of every element in the range."""

    def __init__(self):
        super().__init__(math.gcd, identity=0)

    __repr__ = Monoid.__repr__


class LCM(BinaryOpMonoid):
    """Least common multiple of every element in the range."""

    def __init__(self):
        super().__init__(math.lcm, identity=1)

    __repr__ = Monoid.__repr__


class BitwiseAnd(BinaryOpMonoid):
    """Bitwise ``&`` across the range. Identity is ``-1`` (all bits set)."""

    def __init__(self):
        super().__init__(and_, identity=-1)

    __repr__ = Monoid.__repr__


class BitwiseOr(BinaryOpMonoid):
    """Bitwise ``|`` across the range."""

    def __init__(self):
        super().__init__(or_, identity=0)

    __repr__ = Monoid.__repr__


class BitwiseXor(BinaryOpMonoid):
    """Bitwise ``^`` across the range."""

    def __init__(self):
        super().__init__(xor, identity=0)

    __repr__ = Monoid.__repr__


def _keep_left(left, right):
    return left


def _keep_right(left, right):
    return right


class First(BinaryOpMonoid):
    """First element of the range, or ``None`` if it is empty.

    Order-dependent and non-commutative -- a reminder that folds are merged
    left to right.
    """

    def __init__(self):
        super().__init__(_keep_left)

    def __call__(self, items):
        return next(iter(items), None)

    __repr__ = Monoid.__repr__


class Last(BinaryOpMonoid):
    """Last element of the range, or ``None`` if it is empty."""

    def __init__(self):
        super().__init__(_keep_right)

    def __call__(self, items):
        accumulator = None
        for item in items:
            accumulator = item
        return accumulator

    __repr__ = Monoid.__repr__


class CountResult(int):
    """Element count. A plain ``int``, distinguishable from counted elements."""

    __slots__ = ()


_ZERO = CountResult(0)
_ONE = CountResult(1)


class Count(Monoid[Any, CountResult]):
    """Number of elements in the range.

    ``len`` cannot do this job -- it reports how many *accumulators* it was
    handed, not how many elements they stand for -- so the count is lifted into
    its own type and summed.
    """

    result_type = CountResult

    def empty(self):
        return _ZERO

    def lift(self, element):
        return _ONE

    def combine(self, left, right):
        return CountResult(int(left) + int(right))


class MeanResult(float):
    """Arithmetic mean, carrying the ``total`` and ``count`` that produced it.

    ``float('nan')`` when ``count`` is zero.
    """

    __slots__ = ("total", "count")

    def __new__(cls, total: Any, count: int):
        result = super().__new__(cls, total / count if count else math.nan)
        result.total = total
        result.count = count
        return result


class Mean(Monoid[Any, MeanResult]):
    """Arithmetic mean of the range.

    Exact for integers and other exact numeric types: the running state is a
    sum and a count, and the division happens once per accumulator rather than
    compounding across merges.
    """

    result_type = MeanResult

    def empty(self):
        return MeanResult(0, 0)

    def lift(self, element):
        return MeanResult(element, 1)

    def combine(self, left, right):
        return MeanResult(left.total + right.total, left.count + right.count)


class _MomentsResult(float):
    """Shared state for the variance family: count, running mean, and M2."""

    __slots__ = ("count", "mean", "m2")

    def __new__(cls, count: int, mean: float, m2: float, ddof: int = 0):
        result = super().__new__(cls, cls._value(count, mean, m2, ddof))
        result.count = count
        result.mean = mean
        result.m2 = m2
        return result

    @staticmethod
    def _value(count: int, mean: float, m2: float, ddof: int) -> float:
        raise NotImplementedError


class VarianceResult(_MomentsResult):
    """Variance, carrying the moments that produced it."""

    __slots__ = ()

    @staticmethod
    def _value(count, mean, m2, ddof):
        return m2 / (count - ddof) if count > ddof else math.nan


class StdDevResult(_MomentsResult):
    """Standard deviation, carrying the moments that produced it."""

    __slots__ = ()

    @staticmethod
    def _value(count, mean, m2, ddof):
        return math.sqrt(m2 / (count - ddof)) if count > ddof else math.nan


class _Moments(Monoid[Any, _MomentsResult]):
    """Chan-Golub-LeVeque parallel merge of (count, mean, M2) triples.

    Merging moments rather than raw power sums keeps the result stable for
    series with a large mean relative to their spread, where
    ``sum(x**2) - sum(x)**2 / n`` loses most of its significant digits.
    """

    def __init__(self, ddof: int = 0):
        if ddof < 0:
            raise ValueError(f"ddof must be non-negative, got {ddof}")
        self.ddof = ddof

    def empty(self):
        return self.result_type(0, 0.0, 0.0, self.ddof)

    def lift(self, element):
        return self.result_type(1, float(element), 0.0, self.ddof)

    def combine(self, left, right):
        count = left.count + right.count
        if not count:
            return self.empty()
        delta = right.mean - left.mean
        mean = left.mean + delta * right.count / count
        m2 = left.m2 + right.m2 + delta * delta * left.count * right.count / count
        return self.result_type(count, mean, m2, self.ddof)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(ddof={self.ddof})"


class Variance(_Moments):
    """Variance of the range. ``ddof=1`` gives the sample variance."""

    result_type = VarianceResult


class StdDev(_Moments):
    """Standard deviation of the range. ``ddof=1`` gives the sample stddev."""

    result_type = StdDevResult


class MinMaxResult(NamedTuple):
    """Smallest and largest element of the range."""

    minimum: Any
    maximum: Any

    @property
    def span(self) -> Any:
        """``maximum - minimum``, for numeric elements."""
        return self.maximum - self.minimum


class MinMax(Monoid[Any, MinMaxResult]):
    """Both extremes in one pass, plus ``.span`` for the range width.

    Cheaper than separate ``min`` and ``max`` folds, which walk the partial
    blocks at each end of a query twice.
    """

    result_type = MinMaxResult

    def empty(self):
        return None

    def lift(self, element):
        return MinMaxResult(element, element)

    def combine(self, left, right):
        return MinMaxResult(
            min(left.minimum, right.minimum), max(left.maximum, right.maximum)
        )


class TopKResult(tuple):
    """The selected elements, ordered best first. Shared by ``TopK``/``BottomK``."""

    __slots__ = ()


class TopK(Monoid[Any, TopKResult]):
    """The ``k`` largest elements of the range, descending.

    Each stored accumulator holds at most ``k`` elements, so memory is
    ``O(k * sqrt(n))`` across the whole structure.
    """

    result_type = TopKResult
    _select = staticmethod(heapq.nlargest)

    def __init__(self, k: int, key: Callable[[Any], Any] | None = None):
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        self.k = k
        self.key = key

    def empty(self):
        return TopKResult()

    def lift(self, element):
        return TopKResult((element,))

    def combine(self, left, right):
        return TopKResult(self._select(self.k, chain(left, right), key=self.key))

    def __call__(self, items):
        candidates = []
        for item in items:
            if isinstance(item, TopKResult):
                candidates.extend(item)
            else:
                candidates.append(item)
        return TopKResult(self._select(self.k, candidates, key=self.key))

    def __repr__(self) -> str:
        key = "" if self.key is None else f", key={self.key!r}"
        return f"{type(self).__name__}({self.k}{key})"


class BottomK(TopK):
    """The ``k`` smallest elements of the range, ascending."""

    _select = staticmethod(heapq.nsmallest)


class DistinctResult(frozenset):
    """The distinct elements of the range."""

    __slots__ = ()


class Distinct(Monoid[Any, DistinctResult]):
    """Exact set of distinct elements. Requires hashable elements.

    Exact, and therefore unbounded: every block retains its own distinct
    elements. For high-cardinality streams prefer a mergeable sketch
    (HyperLogLog) wrapped as a ``Monoid``.
    """

    result_type = DistinctResult

    def empty(self):
        return DistinctResult()

    def lift(self, element):
        return DistinctResult((element,))

    def combine(self, left, right):
        return DistinctResult(left | right)

    def __call__(self, items):
        seen = set()
        for item in items:
            if isinstance(item, DistinctResult):
                seen |= item
            else:
                seen.add(item)
        return DistinctResult(seen)


class HistogramResult(Counter):
    """Element counts over the range. A ``Counter``, so ``.most_common`` works."""

    __slots__ = ()


class Histogram(Monoid[Any, HistogramResult]):
    """Frequency of each distinct element. Requires hashable elements.

    The categorical counterpart to ``Count``, and the usual fold for
    status codes, event types, or any other low-cardinality label.
    """

    result_type = HistogramResult

    def empty(self):
        return HistogramResult()

    def lift(self, element):
        return HistogramResult((element,))

    def combine(self, left, right):
        merged = HistogramResult(left)
        merged.update(right)
        return merged

    def __call__(self, items):
        counts = HistogramResult()
        for item in items:
            if isinstance(item, HistogramResult):
                counts.update(item)
            else:
                counts[item] += 1
        return counts


class MaxSubarraySumResult(NamedTuple):
    """Kadane state: the range's total, best prefix, best suffix, and ``best``."""

    total: Any
    prefix: Any
    suffix: Any
    best: Any


class MaxSubarraySum(Monoid[Any, MaxSubarraySumResult]):
    """Largest sum of any contiguous non-empty subrange; read it off ``.best``.

    The classic example of a monoid that needs more state than its answer: the
    best subrange of a merged pair may straddle the seam, so each accumulator
    also carries the totals needed to reconstruct it. Useful for peak load
    windows and longest positive runs.
    """

    result_type = MaxSubarraySumResult

    def empty(self):
        return None

    def lift(self, element):
        return MaxSubarraySumResult(element, element, element, element)

    def combine(self, left, right):
        return MaxSubarraySumResult(
            total=left.total + right.total,
            prefix=max(left.prefix, left.total + right.prefix),
            suffix=max(right.suffix, right.total + left.suffix),
            best=max(left.best, right.best, left.suffix + right.prefix),
        )


class MaxDrawdownResult(NamedTuple):
    """Running extremes plus the largest peak-to-trough drop, ``drawdown``."""

    maximum: Any
    minimum: Any
    drawdown: Any


class MaxDrawdown(Monoid[Any, MaxDrawdownResult]):
    """Largest drop from a peak to a later trough; read it off ``.drawdown``.

    Order matters: the drawdown of two merged ranges includes
    ``left.maximum - right.minimum``, a drop that neither half contains.
    """

    result_type = MaxDrawdownResult

    def empty(self):
        return None

    def lift(self, element):
        return MaxDrawdownResult(element, element, element - element)

    def combine(self, left, right):
        return MaxDrawdownResult(
            maximum=max(left.maximum, right.maximum),
            minimum=min(left.minimum, right.minimum),
            drawdown=max(left.drawdown, right.drawdown, left.maximum - right.minimum),
        )
