# 编程答疑助手（LoRA 微调 Qwen2.5）

一个用 LoRA 微调开源大模型 Qwen2.5-1.5B-Instruct 得到的中文编程答疑助手，专讲 Python 和算法，回答风格固定为：先讲思路，再给可运行代码，最后讲复杂度和注意点。

## 技术路线

- 底座模型：`Qwen/Qwen2.5-1.5B-Instruct`（开源）
- 微调方法：LoRA——冻结底座全部权重，只在注意力与前馈层的线性层旁注入低秩矩阵（r=16），可训练参数约占总参数 1.18%，一张免费 T4 显卡即可完成训练。
- 训练后把 LoRA 权重合并回底座（`merge_and_unload`），再量化为 GGUF（Q8_0），用 Ollama 在本地 CPU 上运行，完全离线、零费用。

## 数据

`data/train.jsonl` 共 40 条中文编程答疑 QA，格式 `{"instruction": ..., "output": ...}`，覆盖：

- 身份介绍 3 条
- Python 基础 15 条（列表推导式、装饰器、生成器、深浅拷贝、args/kwargs、异常处理、文件读写、字典排序、lambda、类与继承、虚拟环境、pip、多线程 GIL、字符串格式化、正则）
- 算法 15 条（二分查找、快排、归并、冒泡、动态规划背包、爬楼梯、最长公共子序列、DFS/BFS、贪心、哈希表、链表反转、两数之和、滑动窗口、双指针、堆）
- 调试与学习方法 7 条

> 诚实标注：这 40 条是自编种子数据，用于跑通微调流程和塑造回答风格，量级远不足以让模型真正「学会」编程，知识主要来自底座模型本身。

## 训练方法

在 Kaggle（GPU T4，免费）上运行：

```bash
pip install transformers peft accelerate datasets
# 若报 torchao 版本不兼容：pip install -U "torchao>=0.16.0"
python train_lora.py
```

超参数：LoRA r=16、alpha=32、dropout=0.05，目标模块 q/k/v/o/gate/up/down_proj；数据重复 8 倍，3 个 epoch，batch size 4，学习率 1e-4，最大长度 512，fp16。训练完成保存合并模型到 `merged_model/`，并自动跑一条测试问题。

导出 GGUF（用 llama.cpp 的转换脚本）：

```bash
git clone --depth 1 https://github.com/ggerganov/llama.cpp
pip install -r llama.cpp/requirements.txt
python llama.cpp/convert_hf_to_gguf.py ./merged_model --outfile ethan-code.gguf --outtype q8_0
```

注意：转换前确保 `merged_model/` 里有底座原版的 `vocab.json`、`merges.txt`、`tokenizer.json`、`tokenizer_config.json`，否则词表写入会报错。

## 本地运行（Ollama）

安装 Ollama 后，在 GGUF 文件所在目录创建 `Modelfile`：

```
FROM ./ethan-code.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.3
SYSTEM "你是 Ethan 微调的编程答疑助手，讲 Python 和算法，回答先讲思路再给代码再讲复杂度。"
```

然后：

```bash
ollama create ethan-code -f Modelfile
ollama run ethan-code
```

## 实际训练结果（2026-12-15，Kaggle Tesla T4）

- 可训练参数 18,464,768 / 总参数 1,562,179,072（1.1820%），120 步（3 epoch）训练 loss 从 2.23 降到 0.038。
- 导出 GGUF（Q8_0）文件 `ethan-code.gguf`，1647 MB。
- 训练后测试「二分查找怎么写」：模型给出了正确的二分查找代码（`lo <= hi`、中点整除、命中/缩小区间分支齐全），并说明了时间复杂度 O(log n) 与有序数组前提。
- 已知小问题：Kaggle 测试时身份回答仍带底座的「Qwen」字样，本地部署时靠 Modelfile 的 SYSTEM 提示词修正身份；本地 Ollama 已实测跑通（MacBook Air）：身份回答正确，快速排序与深浅拷贝能按「思路—代码—复杂度」格式作答；个别细节仍有小模型常见错误，如快排空间复杂度表述不准。

## 局限

- 底座只有 1.5B 参数，推理和代码能力有限，复杂算法题、长代码可能出错，回答需自己运行验证。
- 种子数据仅 40 条，风格塑造为主，不能指望它学到新知识；超出 Python 基础与常见算法的问题质量不保证。
- 本地 CPU 推理速度约每秒十几到几十个 token，适合学习演示，不是生产服务。

## 后续计划

- 扩充训练数据到 1000+ 条（教材习题、力扣题解、真实报错案例），并做质量过滤。
- 换更大底座（如 Qwen2.5-7B）对比效果。
- 加入 RAG：检索官方文档后再回答，减少编造 API 的问题。
- 做一个简单的 Web 聊天界面并部署到云服务器。
