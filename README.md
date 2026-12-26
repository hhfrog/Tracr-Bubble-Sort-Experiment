# Tracr Bubble Sort Experiment

## 验证结果

这个仓库记录一次验证：用 RASP 写出固定长度冒泡排序，再用 [Tracr](https://github.com/google-deepmind/tracr) 编译成 Transformer，然后检查编译出来的模型能不能排对。

输入必须是 5 个数字，每个数字只能是 1 到 5，同一个数字可以重复出现。模型内部会在序列前面加上 `bos`。

全部可能输入一共 \(5^5 = 3125\) 个，其中包括带重复数字的序列。

**结果：3125 / 3125 通过。**

详细结果见 [`repeated_sequence_test.md`](repeated_sequence_test.md)。这个结果只覆盖上述输入范围。长度不是 5，或者出现 1 到 5 以外的值，这个模型都不能处理。

样例：输入 `[3, 5, 1, 4, 2]` 时，模型输出 `['bos', 1, 2, 3, 4, 5]`。

## 文件

- `repeated_sequence_test.md`：3125 个输入的测试汇总。
- `artifacts/bubble_sort/`：编译后导出的参数、结构报告和参数图。
- `bubble_sort.py`：用 RASP 定义冒泡排序。
- `compile_and_dump.py`：把 RASP 程序编译成 Transformer，并导出参数和结构信息。
- `run_bubble_sort_transformer.py`：运行已经编译好的 Transformer。
- `test_repeated_sequences.py`：重新测试全部可能输入。
- `plot_params.py`：重新生成参数可视化图。

## 如需自己复查

查看结果不需要安装任何东西。若要重新运行已经导出的模型：

```powershell
pip install numpy
python run_bubble_sort_transformer.py 35411
python test_repeated_sequences.py
python plot_params.py
```

若要重新编译，需要先安装已经封存的 Tracr：

```powershell
pip install git+https://github.com/google-deepmind/tracr.git
pip install -r requirements.txt
python compile_and_dump.py
```
