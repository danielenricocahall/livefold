import math
import pickle
import statistics
from functools import reduce

import pytest

from livefold import LiveFold, TimeIndexedLiveFold, monoids
from livefold.monoids import (
    BinaryOpMonoid,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BottomK,
    Count,
    Distinct,
    First,
    GCD,
    Histogram,
    LCM,
    Last,
    MaxDrawdown,
    MaxSubarraySum,
    Mean,
    MinMax,
    Monoid,
    StdDev,
    TopK,
    Variance,
)

POSITIVES = [6, 12, 18, 4, 30, 9, 24, 15, 3, 21]
SIGNED = [3, -4, 5, -1, 2, -7, 8, -2, 6, -3, 1, 4]
LABELS = ["a", "b", "a", "c", "b", "a", "d", "c", "b", "a"]


def _equivalent(left, right):
    if isinstance(left, float) and isinstance(right, float):
        both_nan = math.isnan(left) and math.isnan(right)
        return both_nan or left == pytest.approx(right)
    return left == right


RANGE_CASES = [
    ("count", Count(), SIGNED),
    ("mean", Mean(), SIGNED),
    ("variance", Variance(), SIGNED),
    ("sample_variance", Variance(ddof=1), SIGNED),
    ("stddev", StdDev(), SIGNED),
    ("minmax", MinMax(), SIGNED),
    ("top3", TopK(3), SIGNED),
    ("bottom3", BottomK(3), SIGNED),
    ("gcd", GCD(), POSITIVES),
    ("lcm", LCM(), POSITIVES),
    ("bitwise_and", BitwiseAnd(), POSITIVES),
    ("bitwise_or", BitwiseOr(), POSITIVES),
    ("bitwise_xor", BitwiseXor(), POSITIVES),
    ("first", First(), SIGNED),
    ("last", Last(), SIGNED),
    ("distinct", Distinct(), LABELS),
    ("histogram", Histogram(), LABELS),
    ("max_subarray_sum", MaxSubarraySum(), SIGNED),
    ("max_drawdown", MaxDrawdown(), SIGNED),
]


@pytest.mark.parametrize(
    "name,fold,data", RANGE_CASES, ids=[case[0] for case in RANGE_CASES]
)
def test_query_matches_direct_fold_over_every_range(name, fold, data):
    lf = LiveFold(list(data), folds={name: fold})
    for left in range(len(data)):
        for right in range(left, len(data)):
            queried = lf.query(left, right)[name]
            directly = fold(data[left : right + 1])
            assert _equivalent(queried, directly), (left, right, queried, directly)


@pytest.mark.parametrize(
    "name,fold,data", RANGE_CASES, ids=[case[0] for case in RANGE_CASES]
)
def test_folds_stay_correct_across_mutations(name, fold, data):
    lf = LiveFold(list(data), folds={name: fold})
    expected = list(data)

    lf.append(data[0])
    expected.append(data[0])
    lf.extend(data[:3])
    expected.extend(data[:3])
    lf.insert(2, data[-1])
    expected.insert(2, data[-1])
    lf[4] = data[1]
    expected[4] = data[1]
    lf.pop(0)
    expected.pop(0)

    assert list(lf) == expected
    for block_index, block in enumerate(lf.blocks):
        assert _equivalent(lf.folded_values[name][block_index], fold(block))
    assert _equivalent(lf.query(0, len(expected) - 1)[name], fold(expected))


def test_count_counts_elements_not_accumulators():
    lf = LiveFold(list(range(20)), folds={"count": Count()})
    assert lf.query(0, 19) == {"count": 20}
    assert lf.query(3, 7) == {"count": 5}


def test_count_is_an_int():
    lf = LiveFold([1, 2, 3, 4], folds={"count": Count()})
    count = lf.query(0, 3)["count"]
    assert isinstance(count, int)
    assert count + 1 == 5


def test_mean_is_a_float_carrying_its_state():
    lf = LiveFold([1, 2, 3, 4, 5, 6], folds={"mean": Mean()})
    mean = lf.query(0, 5)["mean"]
    assert mean == 3.5
    assert isinstance(mean, float)
    assert (mean.total, mean.count) == (21, 6)


def test_mean_of_empty_fold_is_nan():
    assert math.isnan(Mean()([]))


def test_mean_matches_statistics_over_partial_blocks():
    data = [1.5, -2.25, 8.0, 4.125, 0.5, -6.75, 3.0, 9.5, -1.0]
    lf = LiveFold(list(data), folds={"mean": Mean()})
    assert lf.query(1, 7)["mean"] == pytest.approx(statistics.fmean(data[1:8]))


@pytest.mark.parametrize("ddof", [0, 1])
def test_variance_and_stddev_match_statistics(ddof):
    data = [4.0, 9.0, 11.0, 12.0, 17.0, 5.0, 8.0, 12.0, 14.0]
    lf = LiveFold(
        list(data), folds={"var": Variance(ddof=ddof), "std": StdDev(ddof=ddof)}
    )
    result = lf.query(0, len(data) - 1)
    expected_variance = (
        statistics.pvariance(data) if ddof == 0 else statistics.variance(data)
    )
    assert float(result["var"]) == pytest.approx(expected_variance)
    assert float(result["std"]) == pytest.approx(math.sqrt(expected_variance))


def test_variance_carries_moments():
    lf = LiveFold([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], folds={"var": Variance()})
    variance = lf.query(0, 7)["var"]
    assert variance == pytest.approx(4.0)
    assert variance.count == 8
    assert variance.mean == pytest.approx(5.0)


def test_variance_is_nan_below_the_degrees_of_freedom():
    lf = LiveFold([1.0, 2.0, 3.0, 4.0], folds={"var": Variance(ddof=1)})
    assert math.isnan(lf.query(2, 2)["var"])


def test_variance_stays_stable_for_a_large_offset():
    data = [1e9 + (i % 7) / 8 for i in range(400)]
    lf = LiveFold(list(data), folds={"std": StdDev(ddof=1)})
    assert float(lf.query(0, 399)["std"]) == pytest.approx(statistics.stdev(data))


def test_negative_ddof_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        Variance(ddof=-1)


def test_minmax_reports_both_extremes_and_span():
    lf = LiveFold([5, 1, 9, 3, 7, 2, 8, 4], folds={"extremes": MinMax()})
    extremes = lf.query(0, 7)["extremes"]
    assert (extremes.minimum, extremes.maximum) == (1, 9)
    assert extremes.span == 8


def test_minmax_of_empty_fold_is_none():
    assert MinMax()([]) is None


def test_topk_and_bottomk_order_and_truncate():
    data = [5, 1, 9, 3, 7, 2, 8, 4, 6]
    lf = LiveFold(list(data), folds={"top": TopK(3), "bottom": BottomK(3)})
    result = lf.query(0, 8)
    assert result["top"] == (9, 8, 7)
    assert result["bottom"] == (1, 2, 3)


def test_topk_returns_fewer_than_k_for_a_short_range():
    lf = LiveFold([5, 1, 9, 3], folds={"top": TopK(3)})
    assert lf.query(0, 1)["top"] == (5, 1)


def test_topk_honors_a_key():
    data = ["bee", "a", "kitten", "dog", "hi", "elephant"]
    lf = LiveFold(list(data), folds={"longest": TopK(2, key=len)})
    assert lf.query(0, 5)["longest"] == ("elephant", "kitten")


def test_topk_rejects_a_non_positive_k():
    with pytest.raises(ValueError, match="at least 1"):
        TopK(0)


def test_distinct_deduplicates_across_blocks():
    lf = LiveFold(list(LABELS), folds={"distinct": Distinct()})
    assert lf.query(0, 9) == {"distinct": frozenset("abcd")}
    assert lf.query(0, 3) == {"distinct": frozenset("abc")}


def test_histogram_counts_labels():
    lf = LiveFold(list(LABELS), folds={"histogram": Histogram()})
    histogram = lf.query(0, 9)["histogram"]
    assert histogram == {"a": 4, "b": 3, "c": 2, "d": 1}
    assert histogram.most_common(1) == [("a", 4)]


def test_histogram_treats_strings_as_single_elements():
    lf = LiveFold(["ab", "ab", "cd", "ab"], folds={"histogram": Histogram()})
    assert lf.query(0, 3)["histogram"] == {"ab": 3, "cd": 1}


def test_first_and_last_respect_order():
    data = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    lf = LiveFold(list(data), folds={"first": First(), "last": Last()})
    assert lf.query(0, 8) == {"first": 10, "last": 90}
    assert lf.query(2, 6) == {"first": 30, "last": 70}


def test_first_and_last_of_empty_fold_are_none():
    assert First()([]) is None
    assert Last()([]) is None


def test_max_subarray_sum_spans_a_block_boundary():
    data = [-2, 1, -3, 4, -1, 2, 1, -5, 4]
    lf = LiveFold(list(data), folds={"best": MaxSubarraySum()})
    assert lf.query(0, 8)["best"].best == 6


def test_max_subarray_sum_of_all_negatives_picks_the_largest():
    lf = LiveFold([-5, -2, -9, -4, -1, -8], folds={"best": MaxSubarraySum()})
    assert lf.query(0, 5)["best"].best == -1


def test_max_drawdown_finds_a_peak_to_trough_drop():
    prices = [100, 120, 90, 130, 70, 110, 60, 95, 80]
    lf = LiveFold(list(prices), folds={"drawdown": MaxDrawdown()})
    assert lf.query(0, 8)["drawdown"].drawdown == 70


def test_max_drawdown_is_zero_for_a_rising_series():
    lf = LiveFold([1, 2, 3, 4, 5, 6, 7, 8, 9], folds={"drawdown": MaxDrawdown()})
    assert lf.query(0, 8)["drawdown"].drawdown == 0


def test_gcd_and_lcm_over_a_range():
    lf = LiveFold([12, 18, 24, 30, 36, 48], folds={"gcd": GCD(), "lcm": LCM()})
    assert lf.query(0, 5) == {"gcd": 6, "lcm": 720}


def test_bitwise_folds_over_a_range():
    data = [0b1111, 0b1010, 0b1100, 0b0110, 0b1001, 0b0011]
    lf = LiveFold(
        list(data),
        folds={"and": BitwiseAnd(), "or": BitwiseOr(), "xor": BitwiseXor()},
    )
    assert lf.query(0, 5) == {"and": 0b0000, "or": 0b1111, "xor": 0b0101}


def test_binary_op_monoid_wraps_an_arbitrary_operator():
    lf = LiveFold(
        [3, 1, 4, 1, 5, 9, 2, 6],
        folds={"max": BinaryOpMonoid(max), "sum": BinaryOpMonoid(int.__add__, 0)},
    )
    assert lf.query(0, 7) == {"max": 9, "sum": 31}


def test_binary_op_monoid_without_an_identity_returns_none_when_empty():
    assert BinaryOpMonoid(max)([]) is None
    assert BinaryOpMonoid(max, identity=0)([]) == 0


def test_monoid_handles_a_mix_of_elements_and_accumulators():
    mean = Mean()
    accumulator = mean([1, 2, 3])
    assert mean([accumulator, 4, 5]) == 3.0
    assert mean([accumulator, mean([4, 5])]) == 3.0


def test_extend_into_a_partial_block_merges_accumulators():
    lf = LiveFold([1, 2, 3, 4, 5], folds={"mean": Mean(), "count": Count()})
    lf.extend([6, 7, 8, 9])
    assert lf.folded_values["count"] == [3, 3, 3]
    assert lf.query(0, 8) == {"mean": 5.0, "count": 9}


def test_multiple_monoids_in_one_structure():
    data = [4, 8, 15, 16, 23, 42, 7, 11]
    lf = LiveFold(
        list(data),
        folds={
            "count": Count(),
            "mean": Mean(),
            "extremes": MinMax(),
            "top2": TopK(2),
            "histogram": Histogram(),
        },
    )
    result = lf.query(1, 6)
    window = data[1:7]
    assert result["count"] == len(window)
    assert result["mean"] == pytest.approx(statistics.fmean(window))
    assert (result["extremes"].minimum, result["extremes"].maximum) == (7, 42)
    assert result["top2"] == (42, 23)
    assert sum(result["histogram"].values()) == len(window)


def test_monoids_mix_with_plain_callable_folds():
    lf = LiveFold([1, 2, 3, 4, 5, 6, 7, 8, 9], folds={"sum": sum, "mean": Mean()})
    assert lf.query(0, 8) == {"sum": 45, "mean": 5.0}


def test_time_indexed_query_with_monoids():
    lf = TimeIndexedLiveFold(
        [1, 2, 3, 4, 5, 6],
        folds={"mean": Mean(), "count": Count()},
        timestamps=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    )
    lf.append(7, timestamp=7.0)
    assert lf.query_time_range(2.0, 5.0) == {"mean": 3.5, "count": 4}


def test_monoid_folds_survive_a_pickle_roundtrip():
    lf = LiveFold(
        [3, 1, 4, 1, 5, 9, 2, 6],
        folds={"mean": Mean(), "top2": TopK(2), "gcd": GCD()},
    )
    restored = pickle.loads(pickle.dumps(lf))
    assert list(restored) == list(lf)
    assert restored.query(0, 7) == lf.query(0, 7)


def test_monoid_folds_survive_a_copy():
    lf = LiveFold([3, 1, 4, 1, 5, 9], folds={"extremes": MinMax()})
    duplicate = lf.copy()
    duplicate.append(100)
    assert lf.query(0, 5)["extremes"].maximum == 9
    assert duplicate.query(0, 6)["extremes"].maximum == 100


@pytest.mark.parametrize(
    "name,fold,data", RANGE_CASES, ids=[case[0] for case in RANGE_CASES]
)
def test_combine_is_associative(name, fold, data):
    left, middle, right = data[:3], data[3:6], data[6:]
    left_first = fold([fold([fold(left), fold(middle)]), fold(right)])
    right_first = fold([fold(left), fold([fold(middle), fold(right)])])
    assert _equivalent(left_first, right_first)
    assert _equivalent(left_first, fold(data))


@pytest.mark.parametrize(
    "name,fold,data", RANGE_CASES, ids=[case[0] for case in RANGE_CASES]
)
def test_bulk_fold_matches_pairwise_lift_and_combine(name, fold, data):
    pairwise = reduce(fold.combine, map(fold.lift, data))
    assert _equivalent(fold(data), pairwise)
    assert _equivalent(fold(iter(data)), pairwise)


@pytest.mark.parametrize(
    "name,fold,data", RANGE_CASES, ids=[case[0] for case in RANGE_CASES]
)
def test_fold_handles_interleaved_elements_and_accumulators(name, fold, data):
    interleaved = [
        data[0],
        fold(data[1:4]),
        *data[4:7],
        fold(data[7:9]),
        fold(data[9:]),
    ]
    assert _equivalent(fold(interleaved), fold(data))


def test_monoid_subclass_can_override_the_bulk_hooks():
    class TotalResult(int):
        __slots__ = ()

    class Total(Monoid):
        result_type = TotalResult

        def empty(self):
            return TotalResult(0)

        def lift(self, element):
            return TotalResult(element)

        def combine(self, left, right):
            return TotalResult(int(left) + int(right))

        def lift_many(self, elements):
            return TotalResult(sum(elements))

        def combine_many(self, accumulators):
            return TotalResult(sum(accumulators))

    data = list(range(1, 50))
    lf = LiveFold(data, folds={"total": Total()})
    lf.append(50)
    assert lf.query(0, 49) == {"total": 1275}
    assert lf.query(3, 40) == {"total": sum(range(4, 42))}
    assert type(lf.query(3, 40)["total"]) is TotalResult


def test_monoid_subclass_plugs_into_livefold():
    class SumOfSquaresResult(float):
        __slots__ = ()

    class SumOfSquares(Monoid):
        result_type = SumOfSquaresResult

        def empty(self):
            return SumOfSquaresResult(0.0)

        def lift(self, element):
            return SumOfSquaresResult(float(element) ** 2)

        def combine(self, left, right):
            return SumOfSquaresResult(left + right)

    lf = LiveFold([1, 2, 3, 4, 5, 6, 7, 8, 9], folds={"sq": SumOfSquares()})
    assert lf.query(0, 8) == {"sq": 285.0}
    assert lf.query(2, 4) == {"sq": 50.0}


def test_module_exports_are_importable():
    for name in monoids.__all__:
        assert hasattr(monoids, name)
