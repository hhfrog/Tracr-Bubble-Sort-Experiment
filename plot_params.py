"""Draw nonzero-parameter figures for the compiled bubble_sort Transformer."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE / "artifacts" / "bubble_sort"
PARAMS_PATH = ARTIFACT_DIR / "params.npz"
MAG_SVG = ARTIFACT_DIR / "weight_magnitude.svg"
LAYER_SVG = ARTIFACT_DIR / "layer_nonzero.svg"

POS_COLOR = "#1f7a4d"
NEG_COLOR = "#c4512c"
INK = "#1c1915"
MUTED = "#5e584e"
BG = "#f7f4ee"
GRID = "#e4ddd0"
LAYER_COLORS = ["#e7f0e4", "#c5ddc8", "#7fb08a", "#3d8a62", "#1d5c40"]
EMBED_COLOR = "#d9d3c7"


def load_arrays():
  loaded = np.load(PARAMS_PATH)
  return {key: np.asarray(loaded[key]) for key in loaded.files}


def collect_stats(arrays):
  values = []
  layer_counts = defaultdict(int)
  embed_count = 0
  positive = negative = zero = 0
  value_counts = defaultdict(int)

  for name, array in arrays.items():
    flat = array.astype(np.float64).ravel()
    nonzero = flat[flat != 0]
    values.append(nonzero)
    positive += int((flat > 0).sum())
    negative += int((flat < 0).sum())
    zero += int((flat == 0).sum())
    for value in nonzero:
      value_counts[float(value)] += 1
    if name.startswith("token_embed") or name.startswith("pos_embed"):
      embed_count += int(nonzero.size)
    elif name.startswith("transformer__layer_"):
      layer = int(name.split("__")[1].split("_")[1])
      layer_counts[layer] += int(nonzero.size)
    else:
      raise ValueError(f"未识别的参数名: {name}")

  nonzero_values = np.concatenate(values) if values else np.array([])
  layers = sorted(layer_counts)
  return {
      "total": positive + negative + zero,
      "nonzero": int(nonzero_values.size),
      "positive": positive,
      "negative": negative,
      "zero": zero,
      "value_counts": dict(sorted(value_counts.items())),
      "min_abs": float(np.abs(nonzero_values).min()),
      "max_abs": float(np.abs(nonzero_values).max()),
      "embed_count": embed_count,
      "layer_counts": {layer: layer_counts[layer] for layer in layers},
  }


def doubling_bins(stats):
  min_exp = math.floor(math.log2(stats["min_abs"]))
  max_exp = math.ceil(math.log2(stats["max_abs"]))
  bins = []
  for exp in range(min_exp, max_exp):
    bins.append({
        "exp": exp,
        "lo": 2 ** exp,
        "hi": 2 ** (exp + 1),
        "positive": 0,
        "negative": 0,
    })
  for value, count in stats["value_counts"].items():
    exp = math.floor(math.log2(abs(value)))
    index = exp - min_exp
    if value > 0:
      bins[index]["positive"] += count
    else:
      bins[index]["negative"] += count
  return bins


def svg_text(x, y, text, size=14, fill=INK, anchor="start", weight="400"):
  return (
      f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" '
      f'font-weight="{weight}" text-anchor="{anchor}" '
      f'font-family="Segoe UI, PingFang SC, Microsoft YaHei, sans-serif">'
      f"{text}</text>"
  )


def magnitude_svg(stats, bins):
  width, height = 1100, 700
  left, right, top, bottom = 78, 36, 168, 78
  plot_w = width - left - right
  plot_h = height - top - bottom
  mid_y = top + plot_h / 2
  max_count = max(
      max(item["positive"] for item in bins),
      max(item["negative"] for item in bins),
      1,
  )
  y_max = math.ceil(max_count / 500) * 500
  half_h = plot_h / 2 - 8

  def x_of_exp(exp):
    return left + (exp - bins[0]["exp"]) / len(bins) * plot_w

  def bar_h(count):
    return 0 if y_max == 0 else count / y_max * half_h

  parts = [
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
      f'viewBox="0 0 {width} {height}" role="img" '
      f'aria-label="bubble_sort Transformer 非零权重大小分布">',
      f'<rect width="{width}" height="{height}" fill="{BG}"/>',
      svg_text(36, 42, "非零权重的绝对值只落在 1、50、100", 28, INK, weight="600"),
      svg_text(
          36, 70,
          "正负两侧共用同一计数刻度。每个柱覆盖绝对值翻倍的一段。零权重不画进这张图。",
          14, MUTED),
      svg_text(36, 104, f'{stats["positive"]} 个正权重', 14, POS_COLOR, weight="600"),
      svg_text(220, 104, f'{stats["negative"]} 个负权重', 14, NEG_COLOR, weight="600"),
      svg_text(
          420, 104,
          f'非零 {stats["nonzero"]} / 全部 {stats["total"]}',
          14, MUTED),
  ]

  for count in range(0, y_max + 1, 500):
    y_up = mid_y - bar_h(count)
    y_dn = mid_y + bar_h(count)
    parts.append(
        f'<line x1="{left}" y1="{y_up:.1f}" x2="{left + plot_w}" y2="{y_up:.1f}" '
        f'stroke="{GRID}" stroke-width="1"/>')
    if count:
      parts.append(
          f'<line x1="{left}" y1="{y_dn:.1f}" x2="{left + plot_w}" y2="{y_dn:.1f}" '
          f'stroke="{GRID}" stroke-width="1"/>')
      parts.append(svg_text(left - 10, y_up + 4, str(count), 12, MUTED, "end"))
      parts.append(svg_text(left - 10, y_dn + 4, str(count), 12, MUTED, "end"))
  parts.append(
      f'<line x1="{left}" y1="{mid_y:.1f}" x2="{left + plot_w}" y2="{mid_y:.1f}" '
      f'stroke="{INK}" stroke-width="1.2"/>')
  parts.append(svg_text(left - 10, mid_y + 4, "0", 12, MUTED, "end"))

  bar_w = plot_w / len(bins) * 0.72
  for item in bins:
    x = x_of_exp(item["exp"]) + (plot_w / len(bins) - bar_w) / 2
    if item["positive"]:
      h = bar_h(item["positive"])
      parts.append(
          f'<rect x="{x:.1f}" y="{mid_y - h:.1f}" width="{bar_w:.1f}" '
          f'height="{h:.1f}" fill="{POS_COLOR}"/>')
    if item["negative"]:
      h = bar_h(item["negative"])
      parts.append(
          f'<rect x="{x:.1f}" y="{mid_y:.1f}" width="{bar_w:.1f}" '
          f'height="{h:.1f}" fill="{NEG_COLOR}"/>')

  for item in bins:
    x = x_of_exp(item["exp"])
    parts.append(
        f'<line x1="{x:.1f}" y1="{top + plot_h}" x2="{x:.1f}" '
        f'y2="{top + plot_h + 6}" stroke="{MUTED}" stroke-width="1"/>')
    parts.append(svg_text(x, top + plot_h + 24, str(item["lo"]), 12, MUTED, "middle"))
  end_x = left + plot_w
  parts.append(
      f'<line x1="{end_x:.1f}" y1="{top + plot_h}" x2="{end_x:.1f}" '
      f'y2="{top + plot_h + 6}" stroke="{MUTED}" stroke-width="1"/>')
  parts.append(svg_text(end_x, top + plot_h + 24, str(bins[-1]["hi"]), 12, MUTED, "middle"))
  parts.append(svg_text(
      width / 2, height - 22, "权重绝对值，按 2 的幂分段", 14, MUTED, "middle"))

  plus_one = stats["value_counts"].get(1.0, 0)
  minus_one = stats["value_counts"].get(-1.0, 0)
  fifty = stats["value_counts"].get(50.0, 0)
  hundred = stats["value_counts"].get(100.0, 0)

  x_one = x_of_exp(0) + plot_w / len(bins) / 2
  parts.append(svg_text(x_one, mid_y - bar_h(plus_one) - 28, "权重恰好为 +1", 12, MUTED, "middle"))
  parts.append(svg_text(x_one, mid_y - bar_h(plus_one) - 12, str(plus_one), 13, INK, "middle", "600"))
  parts.append(svg_text(x_one, mid_y + bar_h(minus_one) + 18, str(minus_one), 13, INK, "middle", "600"))
  parts.append(svg_text(x_one, mid_y + bar_h(minus_one) + 34, "权重恰好为 -1", 12, MUTED, "middle"))

  x_fifty = x_of_exp(math.floor(math.log2(50))) + plot_w / len(bins) / 2
  x_hundred = x_of_exp(math.floor(math.log2(100))) + plot_w / len(bins) / 2
  parts.append(svg_text(x_fifty, mid_y - 78, "权重恰好为 50", 12, MUTED, "middle"))
  parts.append(svg_text(x_fifty, mid_y - 62, str(fifty), 13, INK, "middle", "600"))
  parts.append(
      f'<line x1="{x_fifty:.1f}" y1="{mid_y - 56:.1f}" x2="{x_fifty:.1f}" '
      f'y2="{mid_y - bar_h(fifty) - 4:.1f}" stroke="{MUTED}" stroke-width="1"/>')
  parts.append(svg_text(x_hundred, mid_y - 118, "权重恰好为 100", 12, MUTED, "middle"))
  parts.append(svg_text(x_hundred, mid_y - 102, str(hundred), 13, INK, "middle", "600"))
  parts.append(
      f'<line x1="{x_hundred:.1f}" y1="{mid_y - 96:.1f}" x2="{x_hundred:.1f}" '
      f'y2="{mid_y - bar_h(hundred) - 4:.1f}" stroke="{MUTED}" stroke-width="1"/>')

  parts.append("</svg>")
  return "\n".join(parts)


def layer_color(count):
  if count >= 136:
    return LAYER_COLORS[4]
  if count >= 120:
    return LAYER_COLORS[3]
  if count >= 40:
    return LAYER_COLORS[2]
  if count >= 22:
    return LAYER_COLORS[1]
  return LAYER_COLORS[0]


def label_fill(count):
  return "#f7f4ee" if count >= 120 else INK


def _worst_ratio(row, side):
  total = sum(row)
  if not row or side <= 0 or total <= 0:
    return float("inf")
  return max(max(side * side * value / (total * total),
                 total * total / (side * side * value)) for value in row)


def squarify(items, x, y, w, h):
  """Squarified treemap. items must already be sorted largest first."""
  total_count = sum(item["count"] for item in items)
  if total_count <= 0 or w <= 0 or h <= 0:
    return []
  scale = (w * h) / total_count
  remaining = [dict(item, area=item["count"] * scale) for item in items]
  rects = []
  while remaining and w > 0 and h > 0:
    side = min(w, h)
    row = [remaining[0]]
    index = 1
    while index < len(remaining):
      trial = row + [remaining[index]]
      if _worst_ratio([item["area"] for item in trial], side) <= _worst_ratio(
          [item["area"] for item in row], side):
        row = trial
        index += 1
      else:
        break
    remaining = remaining[index:]
    row_area = sum(item["area"] for item in row)
    if w >= h:
      row_w = row_area / h
      cursor = y
      for item in row:
        item_h = item["area"] / row_w
        rects.append((item, x, cursor, row_w, item_h))
        cursor += item_h
      x += row_w
      w -= row_w
    else:
      row_h = row_area / w
      cursor = x
      for item in row:
        item_w = item["area"] / row_h
        rects.append((item, cursor, y, item_w, row_h))
        cursor += item_w
      y += row_h
      h -= row_h
  return rects


def layer_svg(stats):
  width, height = 1100, 720
  layers = stats["layer_counts"]
  max_count = max(layers.values())
  total_nz = stats["nonzero"]
  top_layers = [layer for layer, count in layers.items() if count == max_count]
  top_share = max_count / total_nz * 100

  parts = [
      f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
      f'viewBox="0 0 {width} {height}" role="img" '
      f'aria-label="bubble_sort Transformer 各层非零权重数量">',
      f'<rect width="{width}" height="{height}" fill="{BG}"/>',
      svg_text(
          36, 42,
          f"非零权重最多的层各有 {max_count} 个",
          28, INK, weight="600"),
      svg_text(
          36, 70,
          f"共 {len(layers)} 层。其中 {len(top_layers)} 层并列最多，"
          f"每层占全部非零权重的 {top_share:.1f}%。",
          14, MUTED),
      svg_text(36, 108, "A  按层号排列", 16, INK, weight="600"),
      svg_text(36, 130, "从左到右、从上到下。一格代表一层。", 13, MUTED),
      svg_text(560, 108, "B  按非零权重数量分配面积", 16, INK, weight="600"),
      svg_text(560, 130, f"每块面积对应它在全部 {total_nz} 个非零权重中的份额。", 13, MUTED),
  ]

  # Panel A: 31 layer squares, 8 columns.
  cols = 8
  cell = 48
  gap = 8
  origin_x, origin_y = 36, 150
  for layer, count in layers.items():
    row, col = divmod(layer, cols)
    x = origin_x + col * (cell + gap)
    y = origin_y + row * (cell + gap)
    fill = label_fill(count)
    parts.append(
        f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" '
        f'fill="{layer_color(count)}" stroke="#f7f4ee" stroke-width="1"/>')
    parts.append(svg_text(x + cell / 2, y + 20, str(layer), 12, fill, "middle", "600"))
    parts.append(svg_text(x + cell / 2, y + 36, str(count), 12, fill, "middle"))

  # Embedding square under the grid.
  embed_y = origin_y + math.ceil(len(layers) / cols) * (cell + gap) + 8
  parts.append(
      f'<rect x="{origin_x}" y="{embed_y}" width="{cell}" height="{cell}" '
      f'fill="{EMBED_COLOR}"/>')
  parts.append(svg_text(origin_x + cell / 2, embed_y + 18, "嵌入", 11, INK, "middle"))
  parts.append(svg_text(
      origin_x + cell / 2, embed_y + 33, str(stats["embed_count"]), 11, MUTED, "middle"))

  # Legend.
  legend_y = embed_y + cell + 28
  legend = [
      (LAYER_COLORS[1], "22"),
      (LAYER_COLORS[2], "40"),
      (LAYER_COLORS[3], "120"),
      (LAYER_COLORS[4], "136"),
      (EMBED_COLOR, "嵌入"),
  ]
  lx = origin_x
  for color, label in legend:
    parts.append(f'<rect x="{lx}" y="{legend_y}" width="16" height="16" fill="{color}"/>')
    parts.append(svg_text(lx + 22, legend_y + 13, label, 12, MUTED))
    lx += 78

  # Panel B: treemap.
  items = [
      {"label": str(layer), "count": count, "kind": "layer"}
      for layer, count in layers.items()
  ]
  items.append({
      "label": "嵌入",
      "count": stats["embed_count"],
      "kind": "embed",
  })
  items.sort(key=lambda item: item["count"], reverse=True)
  tx, ty, tw, th = 560, 150, 500, 500
  for item, x, y, w, h in squarify(items, tx, ty, tw, th):
    color = EMBED_COLOR if item["kind"] == "embed" else layer_color(item["count"])
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w - 1.5, 0):.1f}" '
        f'height="{max(h - 1.5, 0):.1f}" fill="{color}"/>')
    if w >= 34 and h >= 28:
      text_fill = "#f7f4ee" if item["kind"] == "layer" and item["count"] >= 120 else INK
      parts.append(svg_text(x + 6, y + 16, item["label"], 12, text_fill, weight="600"))
      if h >= 42:
        parts.append(svg_text(x + 6, y + 32, str(item["count"]), 11, text_fill))

  parts.append(svg_text(
      560, 672, "B 中的数字是层号。嵌入单独成块。", 13, MUTED))
  parts.append("</svg>")
  return "\n".join(parts)


def main():
  stats = collect_stats(load_arrays())
  bins = doubling_bins(stats)
  MAG_SVG.write_text(magnitude_svg(stats, bins), encoding="utf-8")
  LAYER_SVG.write_text(layer_svg(stats), encoding="utf-8")
  print(f"nonzero={stats['nonzero']} positive={stats['positive']} negative={stats['negative']}")
  print(f"values={stats['value_counts']}")
  print(f"wrote {MAG_SVG.name}, {LAYER_SVG.name}")


if __name__ == "__main__":
  main()
