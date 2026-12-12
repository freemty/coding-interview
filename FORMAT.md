# 题目格式

每道题占 `problems/<slug>/` 一个目录，参考答案放在 `solutions/<slug>.py`。完整样例见 `problems/layernorm/` 和 `solutions/layernorm.py`。

## problems/<slug>/meta.json

```json
{
  "title": "LayerNorm",
  "category": "basics",
  "frequency": "必考",
  "order": 2,
  "tags": ["归一化"],
  "points": "沿最后一维归一化；和 nn.LayerNorm 对照",
  "timeout": 90
}
```

- `category` 取值：`basics`（基础层）、`losses`（损失函数）、`transformer`（Transformer 和 LLM）、`tensor`（张量操作）、`algorithms`（算法和数据结构）、`robotics`（机器人与具身，NumPy / PyTorch）、`classic_ml`（经典机器学习，NumPy）。NumPy 题的单测用自写参考实现或性质检验对照。
- `frequency` 取值：`必考`、`常考`、`偶尔考`。
- `order` 是该题在所属类别里的序号，决定列表顺序。
- `points` 原样抄写清单里的“实现要点”。
- `timeout` 可省略，默认 90 秒。

## problems/<slug>/statement.md

中文题面，网页把 `meta.json` 的 `title` 显示为标题，所以正文不写一级标题。公式用 `$...$` 和 `$$...$$`（KaTeX 渲染）。只包含三部分：

- 题目描述：要计算什么（前向的数学定义、输入输出形状、边界约定），不写怎么实现。
- `## 接口`：代码块列出单测导入的全部函数和类的签名（名字、参数、返回值形状），这是做题的人唯一的接口来源。
- `## 要求`：逐条列出单测检查的内容。

不写推导、提示、实现思路、示例代码。数值稳定技巧、该用哪个 API 等内容留给做题的人自己推。写法遵循 chinese-tech-prose 规范。

## problems/<slug>/template.py

空文件。做题的人在空白编辑器里从零开始写，类名、函数名和参数以题面 `## 接口` 一节为准。

## problems/<slug>/test_solution.py

pytest 单测，`from solution import ...` 导入用户代码。

- 每个测试函数写一行中文 docstring，网页把它当作用例说明显示。
- 至少 3 个用例，一般 4 到 8 个；可用 `pytest.mark.parametrize`。
- 有 PyTorch 内置实现的，和内置实现对照（`torch.testing.assert_close`）。
- 带可学习参数的层（归一化层、Linear、Embedding 等）写成 `nn.Module` 类，和 PyTorch 对应模块一样自己持有参数，`forward` 只接收输入；没有参数的运算（激活函数、池化、损失函数等）写成普通函数。卷积题考的是 im2col 的计算，接口按 `F.conv2d` 写成函数，权重作为参数传入。
- 有内置实现的题，用 `ast` 检查不调用对应的内置函数或模块，否则一行就能写完。
- 要求“不写 Python 循环”的题，可以用 `inspect.getsource` 加 `ast` 检查函数体里没有 `for` 和 `while`。
- 带随机性的题固定随机种子，检查确定性性质（例如被截断的 token 永远不会被采样），或用足够多的样本做宽松的统计检验。
- 张量尺寸取小，整个文件在 CPU 上 20 秒内跑完，内存占用低于 1 GB。
- 空白模板必须至少有一个用例不通过。
- 需要额外数据文件时命名为 `fixture_*`，运行时会被复制到同一目录。

## solutions/<slug>.py

参考答案，完整可运行，接口与模板一致，可以带 `if __name__ == "__main__":` 演示。

## 校验

```bash
.venv/bin/python scripts/check.py <slug> [<slug> ...]
.venv/bin/python scripts/check.py --category basics
```

校验标准：参考答案全部通过，空白模板不能全部通过，用例数不少于 3。
