# EmoBind 中文说明

[English](../README.md) · [复现指南](reproducibility.md) · [下载实验包](https://github.com/BoHan-LIN04/EmoBind/releases/tag/v1.0.0)

**Same Emotions, Different Decisions: How Emotion Attribution Shapes Multi-Agent Reasoning**

一组智能体只有一次机会重新解题。听到一句“我有点失望”，它们应该复核谁的答案？我们固定团队中出现的情绪，只交换表达这些情绪的智能体，观察模型的内部表征、核查选择与协作结果如何改变。

![三人联合归属示例](method.png)

图中只有 Riley 的陈述发生变化。Morgan 和 Casey 对“困惑”这条反应的局部匹配分数保持不变。利用其他陈述提供的线索后，获得最高权重的人从 Casey 变成了 Morgan。

## 快速运行

在 Python 3.9 或更高版本的独立环境中执行以下命令。示例、主表和测试都能在 CPU 上运行。

```bash
git clone https://github.com/BoHan-LIN04/EmoBind.git
cd EmoBind
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m emobind
python reproduce.py
python -m unittest discover -s tests -v
```

`python -m emobind` 展示一个真实的 OpenBookQA 案例。三人各发来一条匿名反应，恰好表达失望的那条缺少主题。其余两人的主题帮助模型找到了 Riley。这个案例中，选择复核 Riley 所负责问题的概率由 39.46% 升至 90.95%。

`python reproduce.py` 直接读取仓库自带的分数，重算表 4 的五组方法和配对区间。

| 数据集 | 阅读模型 | 归属正确率，独立 → 联合 | 每百次核查的净纠错数，独立 → 联合 |
|---|---|---:|---:|
| OpenBookQA | Qwen2.5 | 74.84% → 95.18% | 21.94 → 26.63 |
| OpenBookQA | Qwen3 | 72.13% → 94.35% | 14.92 → 17.39 |
| ARC-Easy | Qwen2.5 | 71.56% → 92.09% | 10.82 → 12.92 |
| ARC-Easy | Qwen3 | 72.42% → 94.29% | 10.80 → 13.02 |

归属正确率只统计三人中恰有一人表达不同情绪的组。净纠错数统计所有组，以修正原有错误的次数减去引入新错误的次数，再折算到每百次请求。四组等权平均，联合归属比独立判断多识别对 21.24 个百分点，每百次请求多净纠正 2.87 题。最大权匹配与 EmoBind 在这些组上给出了相同的少数意见人选。

## 使用自己的数据

每行对应一个候选来源，每列对应一条匿名消息。下例用一个示意矩阵说明接口，每个来源恰好发出一条消息。

```python
import numpy as np
from emobind import attribute

scores = np.diag([12.0, 11.0, 10.0])
fit = attribute(scores, blank=2)
print(fit.local_votes[:, 2])
print(fit.joint_votes[:, 2])
```

`blank=2` 会屏蔽第三条消息的主题。独立判断把票均分给三人，联合判断会利用另外两条消息，将票投给第三人。若有两次交换答案字母顺序的 Yes/No 输出，先调用 `mean_log_odds` 计算每个配对的分数。模型接口见 [local_reader.py](../examples/local_reader.py)。

## 完整复现

在 Python 3.9 至 3.12 环境下从仓库根目录运行。

```bash
python -m pip install -r requirements.txt
python reproduce.py --download --full --jobs 2
```

脚本会下载约 128 MiB 的记录包，核验文件摘要，再执行 13 个模块。已有 `replication.zip` 时，可改用 `python reproduce.py --archive /path/to/replication.zip --full`。完成安装后，只运行核心发现和读出分析可以用 `python reproduce.py --only findings readout`。

完整复现使用已记录的模型输出、状态和干预结果重新计算统计量。重新推理需要另行准备模型权重。原始语料的版本、可选核验方式和数据结构见[详细说明](../reproduction/README.md)。

[MIT 许可](../LICENSE)适用于本仓库的软件。使用上游模型和数据集时请遵守各自的许可条款。
