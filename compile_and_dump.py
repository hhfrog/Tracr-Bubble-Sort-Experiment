"""Compile bubble sort, then dump structure and parameters."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"

if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import jax

jax.config.update("jax_default_matmul_precision", "float32")
jax.config.update("jax_platform_name", "cpu")

from tracr.compiler import compiling
from tracr.compiler import craft_graph_to_model
from tracr.compiler import nodes
from tracr.compiler import rasp_to_graph
from tracr.compiler import validating
from tracr.rasp import rasp

from bubble_sort import (  # noqa: E402
    SEQ_LEN,
    VOCAB,
    CachedRASPEvaluator,
    bubble_sort,
    evaluate_rasp,
    make_bubble_sort_stages,
)

BOS = "bos"
PAD = "pad"
SAMPLE = [3, 5, 1, 4, 2]


def _install_compiler_speedups() -> None:
  """Keep Tracr compilation tractable for the unrolled bubble-sort graph.

  This patches two functions inside the installed Tracr package for the
  duration of this process. It does not edit Tracr's source files.

  extract_rasp_graph rewalks shared subgraphs, so tokens/indices are listed in
  sources once per path. Unrolled bubble sort reuses each sequence three times
  per swap, which produces hundreds of thousands of duplicate sources.
  compute_computational_depth then DFS-walks from every duplicate. Unique
  sources plus a depth-improving DFS keep the compiled model equivalent.
  """
  if not hasattr(rasp_to_graph, "extract_rasp_graph"):
    raise RuntimeError("当前安装的 Tracr 没有 rasp_to_graph.extract_rasp_graph")
  if not hasattr(craft_graph_to_model, "compute_computational_depth"):
    raise RuntimeError(
        "当前安装的 Tracr 没有 craft_graph_to_model.compute_computational_depth")
  original_extract = rasp_to_graph.extract_rasp_graph

  def extract_unique_sources(program: rasp.SOp):
    extracted = original_extract(program)
    unique_sources = []
    seen = set()
    for source in extracted.sources:
      source_id = source[nodes.ID]
      if source_id not in seen:
        seen.add(source_id)
        unique_sources.append(source)
    extracted.sources = unique_sources
    return extracted

  def compute_computational_depth(graph, sources_ids):
    computational_depth = {}

    def dfs(node_id, depth):
      previous = computational_depth.get(node_id)
      if previous is not None and depth <= previous:
        return
      computational_depth[node_id] = depth
      for successor_id in graph.successors(node_id):
        if not isinstance(graph.nodes[successor_id][nodes.EXPR], rasp.SOp):
          dfs(successor_id, depth)
        else:
          dfs(successor_id, depth + 1)

    for source_id in sources_ids:
      dfs(source_id, depth=0)

    for node_id in set(graph.nodes) - set(computational_depth):
      computational_depth[node_id] = -1
    return computational_depth

  rasp_to_graph.extract_rasp_graph = extract_unique_sources
  craft_graph_to_model.compute_computational_depth = compute_computational_depth


_install_compiler_speedups()
COMPILER_KWARGS = dict(
    vocab=VOCAB,
    max_seq_len=SEQ_LEN,
    causal=False,
    compiler_bos=BOS,
    compiler_pad=PAD,
    mlp_exactness=100,
)


def _to_numpy(value: Any) -> np.ndarray:
  return np.asarray(value)


def _json_ready(value: Any) -> Any:
  if isinstance(value, dict):
    return {str(k): _json_ready(v) for k, v in value.items()}
  if isinstance(value, (list, tuple)):
    return [_json_ready(v) for v in value]
  if isinstance(value, (np.integer,)):
    return int(value)
  if isinstance(value, (np.floating,)):
    return float(value)
  if isinstance(value, np.ndarray):
    return value.tolist()
  return value


def flatten_params(params: Dict[str, Any],
                   prefix: str = "") -> List[Tuple[str, np.ndarray]]:
  items: List[Tuple[str, np.ndarray]] = []
  for key, value in params.items():
    path = f"{prefix}/{key}" if prefix else str(key)
    if isinstance(value, dict):
      items.extend(flatten_params(value, path))
    else:
      items.append((path, _to_numpy(value)))
  return items


def summarize_array(array: np.ndarray) -> Dict[str, Any]:
  flat = array.reshape(-1)
  nonzero = int(np.count_nonzero(flat))
  summary = {
      "shape": list(array.shape),
      "dtype": str(array.dtype),
      "size": int(array.size),
      "nonzero": nonzero,
      "min": float(np.min(flat)) if flat.size else 0.0,
      "max": float(np.max(flat)) if flat.size else 0.0,
      "mean": float(np.mean(flat)) if flat.size else 0.0,
      "l2": float(np.linalg.norm(flat)) if flat.size else 0.0,
  }
  preview_count = min(8, flat.size)
  summary["preview"] = [float(x) for x in flat[:preview_count]]
  return summary


def group_residual_labels(labels: Sequence[str]) -> Dict[str, List[str]]:
  groups: Dict[str, List[str]] = defaultdict(list)
  for label in labels:
    node = label.split(":", 1)[0]
    groups[node].append(label)
  return dict(groups)


def decode_categorical_residual(
    residual: np.ndarray,
    labels: Sequence[str],
) -> Dict[str, List[Any]]:
  """Argmax-decode each named categorical subspace at every position."""
  groups = group_residual_labels(labels)
  decoded: Dict[str, List[Any]] = {}
  seq_len = residual.shape[0]
  for node, node_labels in groups.items():
    if not all(":" in label for label in node_labels):
      values = []
      index = labels.index(node_labels[0])
      for pos in range(seq_len):
        values.append(float(residual[pos, index]))
      decoded[node] = values
      continue
    indices = [labels.index(label) for label in node_labels]
    values = []
    for pos in range(seq_len):
      slice_ = residual[pos, indices]
      winner = node_labels[int(np.argmax(slice_))]
      values.append(winner.split(":", 1)[1])
    decoded[node] = values
  return decoded


def attention_summary(attn_logits: Sequence[Any]) -> List[Dict[str, Any]]:
  summaries = []
  for layer_i, logits in enumerate(attn_logits):
    arr = _to_numpy(logits)[0]  # [H, T, T]
    heads = []
    for head_i in range(arr.shape[0]):
      head = arr[head_i]
      # Softmax over keys for a readable attention pattern.
      shifted = head - np.max(head, axis=-1, keepdims=True)
      weights = np.exp(shifted)
      weights = weights / np.sum(weights, axis=-1, keepdims=True)
      heads.append({
          "head": head_i,
          "max_logit": float(np.max(head)),
          "argmax_keys": [int(x) for x in np.argmax(weights, axis=-1)],
          "max_weights": [float(x) for x in np.max(weights, axis=-1)],
      })
    summaries.append({
        "layer": layer_i,
        "shape": list(arr.shape),
        "heads": heads,
    })
  return summaries


def rasp_stage_trace(tokens: Sequence[int]) -> List[Dict[str, Any]]:
  evaluator = CachedRASPEvaluator()
  trace = []
  for name, sop in make_bubble_sort_stages():
    trace.append({
        "stage": name,
        "values": list(evaluator.evaluate(sop, list(tokens))),
    })
  return trace


def validate_program(name: str, program: rasp.SOp,
                     samples: Iterable[Sequence[int]]) -> None:
  static_errors = validating.static_validate(program)
  if static_errors:
    reasons = "; ".join(f"{e.expr.name}: {e.reason}" for e in static_errors)
    raise RuntimeError(f"{name} failed static validation: {reasons}")
  samples = [list(sample) for sample in samples]
  # Dynamic validation walks the program with Tracr's uncached evaluator, so
  # run it once on the main sample. Correctness on the other samples uses the
  # cached evaluator.
  dynamic_errors = validating.dynamic_validate(program, samples[0])
  if dynamic_errors:
    reasons = "; ".join(f"{e.expr.name}: {e.reason}" for e in dynamic_errors)
    raise RuntimeError(
        f"{name} failed dynamic validation on {samples[0]}: {reasons}")
  for sample in samples:
    output = evaluate_rasp(program, sample)
    if output != sorted(sample):
      raise RuntimeError(
          f"{name} RASP output {output} != sorted({list(sample)})")


def compile_program(program: rasp.SOp):
  print("Compiling...", flush=True)
  extracted = rasp_to_graph.extract_rasp_graph(program)
  print(
      f"  graph nodes={extracted.graph.number_of_nodes()} "
      f"sources={len(extracted.sources)}",
      flush=True,
  )
  model = compiling.compile_rasp_to_model(program, **COMPILER_KWARGS)
  print(
      f"  layers={model.model_config.num_layers} "
      f"heads={model.model_config.num_heads} "
      f"key_size={model.model_config.key_size} "
      f"mlp_hidden={model.model_config.mlp_hidden_size} "
      f"residual_dim={len(model.residual_labels)}",
      flush=True,
  )
  return model


def dump_model(name: str, program: rasp.SOp, model, sample: Sequence[int],
               extra: Dict[str, Any] | None = None) -> Dict[str, Any]:
  out_dir = ARTIFACTS_DIR / name
  out_dir.mkdir(parents=True, exist_ok=True)

  graph = rasp_to_graph.extract_rasp_graph(program).graph
  model_input = [BOS] + list(sample)
  model_out = model.apply(model_input)
  expected = [BOS] + sorted(sample)

  param_items = flatten_params(model.params)
  param_summaries = {
      path: summarize_array(array) for path, array in param_items
  }
  np.savez_compressed(
      out_dir / "params.npz",
      **{path.replace("/", "__"): array for path, array in param_items},
  )

  residuals = [_to_numpy(x)[0] for x in model_out.residuals]
  last_residual = residuals[-1] if residuals else _to_numpy(
      model_out.input_embeddings)[0]
  decoded_last = decode_categorical_residual(last_residual,
                                             model.residual_labels)

  report = {
      "name": name,
      "sample_content_tokens": list(sample),
      "model_input": model_input,
      "rasp_output": evaluate_rasp(program, sample),
      "model_decoded": list(model_out.decoded),
      "expected_decoded": expected,
      "sorted_ok": list(model_out.decoded) == expected,
      "graph_nodes": graph.number_of_nodes(),
      "graph_edges": graph.number_of_edges(),
      "model_config": {
          "num_layers": model.model_config.num_layers,
          "num_heads": model.model_config.num_heads,
          "key_size": model.model_config.key_size,
          "mlp_hidden_size": model.model_config.mlp_hidden_size,
          "dropout_rate": model.model_config.dropout_rate,
          "layer_norm": model.model_config.layer_norm,
          "causal": model.model_config.causal,
      },
      "residual_dim": len(model.residual_labels),
      "residual_labels": list(model.residual_labels),
      "residual_groups": {
          node: labels
          for node, labels in group_residual_labels(model.residual_labels).items()
      },
      "param_count": int(sum(array.size for _, array in param_items)),
      "param_summaries": param_summaries,
      "input_embeddings_shape": list(_to_numpy(model_out.input_embeddings).shape),
      "residuals_shapes": [list(x.shape) for x in residuals],
      "layer_outputs_shapes": [
          list(_to_numpy(x).shape) for x in model_out.layer_outputs
      ],
      "attn_logits_shapes": [
          list(_to_numpy(x).shape) for x in model_out.attn_logits
      ],
      "attention_summary": attention_summary(model_out.attn_logits),
      "last_residual_decoded": decoded_last,
  }
  if extra:
    report.update(extra)

  (out_dir / "report.json").write_text(
      json.dumps(_json_ready(report), indent=2, ensure_ascii=False),
      encoding="utf-8",
  )
  (out_dir / "residual_labels.txt").write_text(
      "\n".join(model.residual_labels) + "\n",
      encoding="utf-8",
  )

  lines = [
      f"# {name}",
      "",
      f"sample: {list(sample)}",
      f"RASP output: {report['rasp_output']}",
      f"model decoded: {report['model_decoded']}",
      f"sorted_ok: {report['sorted_ok']}",
      "",
      "## model_config",
      json.dumps(report["model_config"], indent=2),
      "",
      f"graph nodes: {report['graph_nodes']}",
      f"graph edges: {report['graph_edges']}",
      f"residual_dim: {report['residual_dim']}",
      f"param_count: {report['param_count']}",
      "",
      "## residual groups",
  ]
  for node, labels in report["residual_groups"].items():
    lines.append(f"- {node}: {len(labels)} dims -> {labels}")
  lines.extend(["", "## parameters"])
  for path, summary in param_summaries.items():
    lines.append(
        f"- {path}: shape={summary['shape']} nonzero={summary['nonzero']}/"
        f"{summary['size']} min={summary['min']:.4g} max={summary['max']:.4g} "
        f"preview={summary['preview']}"
    )
  lines.extend(["", "## last residual decoded"])
  for node, values in decoded_last.items():
    lines.append(f"- {node}: {values}")
  (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
  return report


def write_index(reports: Dict[str, Dict[str, Any]]) -> None:
  lines = [
      "# Compiled sort models",
      "",
      "Generated by `compile_and_dump.py`.",
      "",
  ]
  for name, report in reports.items():
    cfg = report["model_config"]
    lines.extend([
        f"## {name}",
        "",
        f"- sorted_ok: `{report['sorted_ok']}`",
        f"- decoded: `{report['model_decoded']}`",
        f"- layers: {cfg['num_layers']}",
        f"- heads: {cfg['num_heads']}",
        f"- key_size: {cfg['key_size']}",
        f"- mlp_hidden_size: {cfg['mlp_hidden_size']}",
        f"- residual_dim: {report['residual_dim']}",
        f"- param_count: {report['param_count']}",
        f"- details: [`{name}/summary.md`]({name}/summary.md)",
        "",
    ])
  (ARTIFACTS_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
  ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
  samples = [
      SAMPLE,
      [1, 2, 3, 4, 5],
      [5, 4, 3, 2, 1],
      [2, 4, 1, 2, 3],
  ]

  print("Validating RASP program...", flush=True)
  validate_program("bubble_sort", bubble_sort, samples)
  print("RASP validation passed.", flush=True)

  reports = {}

  print("=== bubble_sort ===", flush=True)
  bubble_model = compile_program(bubble_sort)
  reports["bubble_sort"] = dump_model(
      "bubble_sort",
      bubble_sort,
      bubble_model,
      SAMPLE,
      extra={"rasp_stage_trace": rasp_stage_trace(SAMPLE)},
  )

  write_index(reports)

  failed = [name for name, report in reports.items() if not report["sorted_ok"]]
  if failed:
    raise SystemExit(f"Compiled models failed to sort: {failed}")
  print(f"Wrote artifacts to {ARTIFACTS_DIR}", flush=True)


if __name__ == "__main__":
  main()
