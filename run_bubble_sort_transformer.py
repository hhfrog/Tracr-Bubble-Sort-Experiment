"""Run the already compiled bubble_sort Transformer on new inputs.

Model sizes, vocab, and output columns are read from summary.md.
Parameters are loaded from params.npz. This script does not recompile RASP
and does not call the RASP evaluator.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ARTIFACT_DIR = HERE / "artifacts" / "bubble_sort"
SUMMARY_PATH = ARTIFACT_DIR / "summary.md"
PARAMS_PATH = ARTIFACT_DIR / "params.npz"


def _parse_label_value(label: str) -> Any:
  if ":" not in label:
    return label
  raw = label.split(":", 1)[1]
  if re.fullmatch(r"-?\d+", raw):
    return int(raw)
  return raw


def load_summary(path: Path = SUMMARY_PATH) -> Dict[str, Any]:
  if not path.exists():
    raise FileNotFoundError(f"找不到 summary: {path}")
  text = path.read_text(encoding="utf-8")

  config_match = re.search(
      r"## model_config\s*(\{.*?\})", text, flags=re.DOTALL)
  if config_match is None:
    raise ValueError("summary.md 里没有 model_config")
  config = json.loads(config_match.group(1))

  residual_dim_match = re.search(r"^residual_dim:\s*(\d+)\s*$", text, re.MULTILINE)
  if residual_dim_match is None:
    raise ValueError("summary.md 里没有 residual_dim")

  groups = {}
  for match in re.finditer(
      r"^- ([^:]+): (\d+) dims -> (\[.*\])\s*$", text, re.MULTILINE):
    name = match.group(1)
    labels = ast.literal_eval(match.group(3))
    groups[name] = labels

  if "tokens" not in groups or "indices" not in groups:
    raise ValueError("summary.md 的 residual groups 里缺少 tokens 或 indices")

  pos_match = re.search(
      r"pos_embed/embeddings: shape=\[(\d+), (\d+)\]", text)
  tok_match = re.search(
      r"token_embed/embeddings: shape=\[(\d+), (\d+)\]", text)
  if pos_match is None or tok_match is None:
    raise ValueError("summary.md 里没有 embedding 的 shape")

  output_name = next(iter(groups))
  token_labels = groups["tokens"]
  token_values = [_parse_label_value(label) for label in token_labels]
  bos_token = next(value for value in token_values if value == "bos")
  content_vocab = [value for value in token_values if isinstance(value, int)]
  output_values = [_parse_label_value(label) for label in groups[output_name]]

  spec = {
      "num_layers": int(config["num_layers"]),
      "num_heads": int(config["num_heads"]),
      "key_size": int(config["key_size"]),
      "mlp_hidden_size": int(config["mlp_hidden_size"]),
      "dropout_rate": float(config["dropout_rate"]),
      "layer_norm": bool(config["layer_norm"]),
      "causal": bool(config["causal"]),
      "residual_dim": int(residual_dim_match.group(1)),
      "seq_len": int(pos_match.group(1)),
      "content_len": len(groups["indices"]),
      "token_to_id": {value: index for index, value in enumerate(token_values)},
      "content_vocab": content_vocab,
      "bos_token": bos_token,
      "output_name": output_name,
      "output_values": output_values,
      "output_dim": len(output_values),
  }
  if spec["layer_norm"] or spec["causal"] or spec["dropout_rate"] != 0.0:
    raise ValueError(
        "当前推理脚本只支持 summary.md 里 layer_norm=false、causal=false、"
        "dropout_rate=0 的模型")
  if int(tok_match.group(1)) != len(token_values):
    raise ValueError("token embedding 行数和 tokens 标签数量不一致")
  if int(pos_match.group(2)) != spec["residual_dim"]:
    raise ValueError("pos embedding 列数和 residual_dim 不一致")
  return spec


def parse_tokens(raw: str, spec: Dict[str, Any]) -> List[int]:
  text = raw.strip().replace(",", " ")
  if " " in text:
    parts = text.split()
  else:
    parts = list(text)
  content_len = spec["content_len"]
  if len(parts) != content_len:
    raise ValueError(f"需要正好 {content_len} 个数字，收到 {len(parts)} 个: {parts}")
  allowed = {str(value) for value in spec["content_vocab"]}
  tokens = []
  for part in parts:
    if part not in allowed:
      raise ValueError(
          f"每个数字必须属于 {spec['content_vocab']}，收到 {part}")
    tokens.append(int(part))
  return tokens


def load_params(path: Path = PARAMS_PATH) -> dict:
  if not path.exists():
    raise FileNotFoundError(f"找不到参数文件: {path}")
  loaded = np.load(path)
  return {key: loaded[key] for key in loaded.files}


def attention(x: np.ndarray, params: dict, layer: int, spec: Dict[str, Any]) -> np.ndarray:
  prefix = f"transformer__layer_{layer}__attn__"
  query = x @ params[prefix + "query__w"] + params[prefix + "query__b"]
  key = x @ params[prefix + "key__w"] + params[prefix + "key__b"]
  value = x @ params[prefix + "value__w"] + params[prefix + "value__b"]

  seq_len = x.shape[0]
  num_heads = spec["num_heads"]
  key_size = spec["key_size"]
  query = query.reshape(seq_len, num_heads, key_size)
  key = key.reshape(seq_len, num_heads, key_size)
  value = value.reshape(seq_len, num_heads, key_size)

  logits = np.einsum("thd,Thd->htT", query, key) / np.sqrt(key_size)
  logits = logits - logits.max(axis=-1, keepdims=True)
  weights = np.exp(logits)
  weights = weights / weights.sum(axis=-1, keepdims=True)
  heads = np.einsum("htT,Thd->thd", weights, value).reshape(
      seq_len, num_heads * key_size)
  return heads @ params[prefix + "linear__w"] + params[prefix + "linear__b"]


def mlp(x: np.ndarray, params: dict, layer: int) -> np.ndarray:
  prefix = f"transformer__layer_{layer}__mlp__"
  hidden = np.maximum(
      x @ params[prefix + "linear_1__w"] + params[prefix + "linear_1__b"], 0.0)
  return hidden @ params[prefix + "linear_2__w"] + params[prefix + "linear_2__b"]


def run_transformer(tokens: Sequence[int], params: dict, spec: Dict[str, Any]) -> dict:
  token_to_id = spec["token_to_id"]
  ids = np.array(
      [token_to_id[spec["bos_token"]], *[token_to_id[token] for token in tokens]])
  residual = (
      params["token_embed__embeddings"][ids]
      + params["pos_embed__embeddings"][np.arange(len(ids))]
  )

  for layer in range(spec["num_layers"]):
    residual = residual + attention(residual, params, layer, spec)
    residual = residual + mlp(residual, params, layer)

  output_dim = spec["output_dim"]
  scores = residual[:, :output_dim]
  class_ids = scores.argmax(axis=1)
  decoded = [spec["bos_token"]] + [
      spec["output_values"][int(class_ids[i])] for i in range(1, len(ids))
  ]
  return {
      "input": [spec["bos_token"], *tokens],
      "decoded": decoded,
      "scores": scores,
      "last_residual": residual,
  }


def format_result(result: dict, spec: Dict[str, Any]) -> str:
  scores = np.round(result["scores"], 6)
  output_labels = [
      f"{spec['output_name']}:{value}" for value in spec["output_values"]
  ]
  lines = [
      f"模型输入: {result['input']}",
      f"Transformer 输出: {result['decoded']}",
      f"最后残差前 {spec['output_dim']} 列，列名依次是 "
      + "、".join(output_labels) + ":",
      np.array2string(scores, separator=", "),
  ]
  return "\n".join(lines)


def run_one(raw: str, params: dict, spec: Dict[str, Any]) -> None:
  tokens = parse_tokens(raw, spec)
  print(format_result(run_transformer(tokens, params, spec), spec))


def interactive(params: dict, spec: Dict[str, Any]) -> None:
  print("已加载编译好的 bubble_sort Transformer。")
  print(
      f"输入 {spec['content_len']} 个数字，每个数字属于 {spec['content_vocab']}。"
      "直接回车退出。")
  while True:
    try:
      raw = input("> ").strip()
    except EOFError:
      print()
      break
    if not raw:
      break
    try:
      run_one(raw, params, spec)
    except ValueError as exc:
      print(exc)


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description="用已保存的参数运行编译好的 bubble_sort Transformer")
  parser.add_argument(
      "inputs",
      nargs="*",
      help="一个或多个输入，例如 35411 或 3 5 4 1 1",
  )
  args = parser.parse_args(argv)
  spec = load_summary()
  params = load_params()

  if not args.inputs:
    interactive(params, spec)
    return 0

  raw_inputs = args.inputs
  if (len(raw_inputs) == spec["content_len"]
      and all(item.isdigit() for item in raw_inputs)):
    raw_inputs = [" ".join(raw_inputs)]

  for raw in raw_inputs:
    run_one(raw, params, spec)
  return 0


if __name__ == "__main__":
  sys.exit(main())
