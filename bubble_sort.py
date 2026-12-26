"""Unrolled bubble sort as a Tracr-compilable RASP program.

RASP has no loops, so the classic nested loops are expanded for a fixed
sequence length of 5. Each adjacent compare-and-swap is:

  1. broadcast seq[j] and seq[j+1] to every position
  2. decide whether the pair is out of order
  3. rewrite each index to the source position it should read from
  4. gather seq through that source selector
"""

from __future__ import annotations

from typing import List, Sequence, Tuple, Union

from tracr.rasp import rasp

SEQ_LEN = 5
VOCAB = {1, 2, 3, 4, 5}


class CachedRASPEvaluator(rasp.DefaultRASPEvaluator):
  """Default RASP evaluator with per-expression caching.

  The stock evaluator recomputes shared subgraphs. Unrolled bubble sort reuses
  each previous sequence three times per swap, so caching is required for
  interactive evaluation.
  """

  def __init__(self):
    super().__init__()
    self._cache = {}

  def evaluate(
      self, expr: rasp.RASPExpr, xs: Sequence[rasp.Value]
  ) -> Union[Sequence[rasp.Value], rasp.SelectorValue]:
    key = (expr.label, tuple(xs))
    if key not in self._cache:
      self._cache[key] = super().evaluate(expr, xs)
    return self._cache[key]


def _constant_index(index: int, name: str) -> rasp.SOp:
  """Categorical SOp whose every position holds `index`."""
  return rasp.Map(lambda _, value=index: value, rasp.indices).named(name)


def _broadcast_at(seq: rasp.SOp, index: int, name: str) -> rasp.SOp:
  """Copy seq[index] to every position. Selector width is 1."""
  query = _constant_index(index, f"{name}_query")
  selector = rasp.Select(rasp.indices, query,
                         rasp.Comparison.EQ).named(f"{name}_select")
  return rasp.Aggregate(selector, seq).named(name)


def _pick_source(j: int):
  """Return a categorical source index for an adjacent swap at pair (j, j+1)."""

  def pick(i: int, should_swap: bool) -> int:
    if i == j:
      return j + 1 if should_swap else j
    if i == j + 1:
      return j if should_swap else j + 1
    return i

  return pick


def adjacent_swap(seq: rasp.SOp, j: int, tag: str) -> rasp.SOp:
  """Compare seq[j] with seq[j+1] and swap them when out of ascending order."""
  left = _broadcast_at(seq, j, f"{tag}_left")
  right = _broadcast_at(seq, j + 1, f"{tag}_right")
  should_swap = rasp.SequenceMap(lambda a, b: a > b, left,
                                 right).named(f"{tag}_gt")
  source = rasp.SequenceMap(_pick_source(j), rasp.indices,
                            should_swap).named(f"{tag}_src")
  selector = rasp.Select(rasp.indices, source,
                         rasp.Comparison.EQ).named(f"{tag}_gather")
  return rasp.Aggregate(selector, seq).named(f"{tag}_seq")


def make_bubble_sort_stages(
    seq_len: int = SEQ_LEN) -> List[Tuple[str, rasp.SOp]]:
  """Return (stage_name, sequence SOp) after tokens and after every swap."""
  if seq_len < 1:
    raise ValueError(f"seq_len must be >= 1, got {seq_len}")

  seq: rasp.SOp = rasp.tokens
  stages: List[Tuple[str, rasp.SOp]] = [("tokens", seq)]
  for pass_i in range(seq_len - 1):
    for j in range(seq_len - 1 - pass_i):
      tag = f"p{pass_i}_j{j}"
      seq = adjacent_swap(seq, j, tag=tag)
      stages.append((f"{tag}_seq", seq))
  stages.append(("bubble_sort", seq.named("bubble_sort")))
  return stages


def make_bubble_sort(seq_len: int = SEQ_LEN) -> rasp.SOp:
  """Build the unrolled bubble-sort SOp for a fixed sequence length."""
  return make_bubble_sort_stages(seq_len)[-1][1]


def bubble_sort_passes(seq_len: int = SEQ_LEN) -> List[Tuple[int, int]]:
  """Return the unrolled (pass_i, j) compare-and-swap schedule."""
  steps = []
  for pass_i in range(seq_len - 1):
    for j in range(seq_len - 1 - pass_i):
      steps.append((pass_i, j))
  return steps


def evaluate_rasp(program: rasp.SOp, tokens: Sequence[int]) -> List[int]:
  """Evaluate a RASP program on content tokens (no BOS)."""
  return list(CachedRASPEvaluator().evaluate(program, list(tokens)))


bubble_sort = make_bubble_sort()


if __name__ == "__main__":
  samples = [
      [3, 5, 1, 4, 2],
      [1, 2, 3, 4, 5],
      [5, 4, 3, 2, 1],
      [2, 4, 1, 2, 3],
  ]
  for sample in samples:
    print(sample, "->", evaluate_rasp(bubble_sort, sample))
