"""Exact pair-error accounting and bounded examples from clustering assignments.

No pair products are materialised. Counts come from contingency cells; examples
are deterministic witnesses, not a representative sample or inferred causes.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

EXAMPLE_LIMIT = 5
PARTITION_LIMIT = 5
MEMBER_LIMIT = 3


def _pairs(size: int) -> int:
    return size * (size - 1) // 2


def analyze_cluster_errors(
    truth: Mapping[int, int], predicted: Mapping[int, int]
) -> dict[str, Any]:
    """Account for every labelled item; ignore additional unlabelled predictions.

    Retain five groups per error kind, five partitions per retained group, and
    three smallest item IDs per cell. A witness always crosses the first two
    retained partitions. Group ranks use error pairs descending then label
    ascending; partitions use size descending then label ascending.
    """
    missing = truth.keys() - predicted.keys()
    if missing:
        raise ValueError(
            f"missing predictions for {len(missing)} of {len(truth)} labelled items; "
            "error analysis requires complete coverage"
        )
    joint: Counter[tuple[int, int]] = Counter()
    samples: dict[tuple[int, int], list[int]] = defaultdict(list)
    true_sizes: Counter[int] = Counter()
    pred_sizes: Counter[int] = Counter()
    for item, true_label in truth.items():
        pred_label = predicted[item]
        cell = (true_label, pred_label)
        joint[cell] += 1
        true_sizes[true_label] += 1
        pred_sizes[pred_label] += 1
        # A max heap keeps a bounded, order-independent sample per cell.
        sample = samples[cell]
        if len(sample) < MEMBER_LIMIT:
            heapq.heappush(sample, -item)
        elif item < -sample[0]:
            heapq.heapreplace(sample, -item)

    true_cells: dict[int, list[tuple[int, int]]] = defaultdict(list)
    pred_cells: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (true_label, pred_label), size in joint.items():
        true_cells[true_label].append((pred_label, size))
        pred_cells[pred_label].append((true_label, size))

    def groups(
        sizes: Counter[int], cells: dict[int, list[tuple[int, int]]], *, split: bool
    ) -> tuple[int, list[dict[str, Any]]]:
        errors = {
            label: _pairs(size) - sum(_pairs(n) for _, n in cells[label])
            for label, size in sizes.items()
            if len(cells[label]) > 1
        }
        selected = heapq.nsmallest(EXAMPLE_LIMIT, errors, key=lambda x: (-errors[x], x))
        result: list[dict[str, Any]] = []
        for label in selected:
            partitions: list[dict[str, Any]] = []
            for other, size in heapq.nsmallest(
                PARTITION_LIMIT, cells[label], key=lambda c: (-c[1], c[0])
            ):
                cell = (label, other) if split else (other, label)
                partitions.append(
                    {
                        "label": other,
                        "items": size,
                        "sample_item_ids": sorted(-item for item in samples[cell]),
                        "omitted_items": max(0, size - MEMBER_LIMIT),
                    }
                )
            result.append(
                {
                    "label": label,
                    "items": sizes[label],
                    "error_pairs": errors[label],
                    "partition_count": len(cells[label]),
                    "omitted_partitions": max(0, len(cells[label]) - PARTITION_LIMIT),
                    "partitions": partitions,
                    "witness_item_ids": [p["sample_item_ids"][0] for p in partitions[:2]],
                }
            )
        return len(errors), result

    split_count, splits = groups(true_sizes, true_cells, split=True)
    merge_count, merges = groups(pred_sizes, pred_cells, split=False)
    tp = sum(_pairs(size) for size in joint.values())
    gold_pairs = sum(_pairs(size) for size in true_sizes.values())
    predicted_pairs = sum(_pairs(size) for size in pred_sizes.values())
    fp, fn = predicted_pairs - tp, gold_pairs - tp
    return {
        "schema_version": 1,
        "items": len(truth),
        "ignored_unlabelled_predictions": len(predicted.keys() - truth.keys()),
        "true_positive_pairs": tp,
        "false_positive_pairs": fp,
        "false_negative_pairs": fn,
        "true_negative_pairs": _pairs(len(truth)) - tp - fp - fn,
        "gold_positive_pairs": gold_pairs,
        "predicted_positive_pairs": predicted_pairs,
        "split_story_count": split_count,
        "merged_cluster_count": merge_count,
        "omitted_split_stories": max(0, split_count - EXAMPLE_LIMIT),
        "omitted_merged_clusters": max(0, merge_count - EXAMPLE_LIMIT),
        "example_limit": EXAMPLE_LIMIT,
        "partition_limit": PARTITION_LIMIT,
        "member_limit": MEMBER_LIMIT,
        "splits": splits,
        "merges": merges,
        "policy": (
            "Exact pair counts on the selected labelled test population. Examples rank by "
            "error-pair count descending, then label ascending; partitions rank by size "
            "descending, then label ascending; member samples use smallest stream item IDs. "
            "Examples are bounded witnesses, not random samples or causal explanations. "
            "A split pair is same gold story/different predictions; a merge pair is different "
            "gold stories/same prediction. Gold labels are treated as supplied, not verified."
        ),
    }
