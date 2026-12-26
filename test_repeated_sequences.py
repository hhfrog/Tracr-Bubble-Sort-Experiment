"""Batch-test the compiled bubble_sort Transformer on all length-5 sequences.

Each position may be any value in the vocab, so repeats are allowed.
For vocab size 5 this is 5**5 = 3125 cases.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULT_PATH = HERE / "repeated_sequence_test.md"
if str(HERE) not in sys.path:
  sys.path.insert(0, str(HERE))

from run_bubble_sort_transformer import (  # noqa: E402
    load_params,
    load_summary,
    run_transformer,
)


def main() -> int:
  spec = load_summary()
  params = load_params()
  vocab = list(spec["content_vocab"])
  cases = list(itertools.product(vocab, repeat=spec["content_len"]))

  errors = []
  correct = 0
  for tokens in cases:
    result = run_transformer(tokens, params, spec)
    expected = [spec["bos_token"], *sorted(tokens)]
    if result["decoded"] == expected:
      correct += 1
    else:
      errors.append((list(tokens), result["decoded"]))

  total = len(cases)
  lines = [
      "# bubble_sort Transformer 可重复全排列测试",
      "",
      "## 测试结果汇总",
      "",
      f"- 样例数: {total}",
      f"- 正确: {correct}",
      f"- 错误: {len(errors)}",
      "",
      "## 错误例子",
      "",
  ]
  if not errors:
    lines.append("无")
  else:
    for tokens, decoded in errors:
      lines.append(f"- 输入: {tokens}")
      lines.append(f"  Transformer 输出: {decoded}")

  RESULT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
  print(f"样例数: {total}")
  print(f"正确: {correct}")
  print(f"错误: {len(errors)}")
  print(f"结果写入: {RESULT_PATH}")
  return 0 if not errors else 1


if __name__ == "__main__":
  raise SystemExit(main())
