# Generative ABSA Based on LLMs

基于大语言模型的**生成式方面级情感分析**（Generative Aspect-Based Sentiment Analysis, ABSA）课程项目：以 **Qwen3-8B** 为基座，结合 **Unsloth LoRA 微调**与 **vLLM 推理加速**，对加密货币领域的社交媒体文本进行方面抽取与情感极性联合预测。

> NLP 课程项目

## 任务定义

给定一条 Reddit 加密货币帖子，模型需要同时输出：

1. **方面（Aspect）**：文本中涉及的目标方面，限定为 5 类
   - `Price`：价格走势、交易、投资回报
   - `Regulation`：监管政策、法律问题、SEC
   - `Technology`：网络性能、安全、升级、技术特性
   - `Adoption`：企业/国家/公众采用情况
   - `Mining`：挖矿运营、能耗、硬件
2. **情感（Sentiment）**：每个方面对应的极性 —— `Positive` / `Negative` / `Neutral`

输出格式为结构化文本：

```text
Aspect: Price, Sentiment: Negative; Aspect: Technology, Sentiment: Positive
```

## 整体流程

![ABSA Pipeline](picture/ABSA_pipeline.png)

| 步骤 | 脚本 | 说明 |
|---|---|---|
| 1. 弱标注（Silver Labels） | `construct_absa_data_vllm.py` | 用 vLLM 部署 Qwen3-8B 零样本抽取方面/情感/证据片段，输出 JSON 弱标注 |
| 2. 数据构造 | `prepare_absa_dataset.py` | 将弱标注整理为 SFT 训练格式（`### Response:` 结构化输出） |
| 3. 数据校验 | `verify_data.py` / `verify_processed_data.py` | 检查原始与处理后的数据质量 |
| 4. LoRA 微调 | `train_absa.py` | Unsloth 4-bit 加载 Qwen3-8B，SFTTrainer 训练（max_seq_len 2048） |
| 5. 权重合并 | `merge_model.py` | LoRA 权重合并为 16-bit 全量模型，供 vLLM 加载 |
| 6. 评测 | `evaluate_absa_vllm.py` | vLLM 批量推理，解析输出并计算方面/情感/联合指标 |
| 7. 基线对比 | `evaluate_baseline_hf.py` | Qwen3-8B 零样本直接分类的基线结果 |

## 评测结果

### 微调模型（vLLM，102 条测试样本）

| 指标 | 数值 |
|---|---|
| Aspect Recall | **0.9706** |
| Aspect Precision | 0.6213 |
| Aspect F1 | 0.7577 |
| Sentiment Accuracy | **0.8148** |
| Joint F1 | **0.6166** |
| Joint Precision / Recall | 0.5063 / 0.7883 |

![Evaluation](picture/evaluate.png)

### 零样本基线（Qwen3-8B，5501 条测试样本）

| 指标 | 数值 |
|---|---|
| Accuracy | 0.3605 |
| Weighted F1 | 0.2764 |

![Baseline](picture/baseline.png)

> 说明：两者测试集规模不同（微调评测取 ABSA 构造测试集 102 条，基线为原始情感分类测试集 5501 条），数值仅供趋势参考——LoRA 微调后模型在方面召回与联合预测上显著优于零样本输出。

## 环境依赖

- Python 3.10+
- `torch`、`transformers`、`trl`、`unsloth`、`vllm`、`datasets`、`scikit-learn`、`tqdm`
- 原始实验在 AutoDL GPU 容器中完成（模型约 15.3 GB 显存占用，80 GB KV cache）

## 使用方法

各脚本的路径以 `CONFIG` 字典 / 顶部常量形式写在文件开头，运行前请按自己的数据与模型路径修改。

```bash
# 1. vLLM 零样本生成弱标注
python construct_absa_data_vllm.py

# 2. 构造 SFT 训练数据
python prepare_absa_dataset.py

# 3. 数据校验
python verify_data.py && python verify_processed_data.py

# 4. LoRA 微调
python train_absa.py

# 5. 合并权重
python merge_model.py

# 6. 评测微调模型
python evaluate_absa_vllm.py

# 7. 评测零样本基线
python evaluate_baseline_hf.py
```

## 目录结构

```text
├── construct_absa_data_vllm.py   # vLLM 零样本弱标注
├── prepare_absa_dataset.py       # SFT 数据构造
├── verify_data.py                # 原始数据校验
├── verify_processed_data.py      # 处理后数据校验
├── train_absa.py                 # Unsloth LoRA 微调
├── merge_model.py                # LoRA → 16-bit 合并
├── evaluate_absa_vllm.py         # 微调模型评测
├── evaluate_baseline_hf.py       # 零样本基线评测
├── picture/                      # 流程图与运行结果截图
└── output/                       # 训练与评测产物目录
```
