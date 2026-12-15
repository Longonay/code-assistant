"""在 Kaggle（GPU T4）运行：LoRA 微调 Qwen2.5-1.5B-Instruct。

先运行: !pip install -q transformers peft accelerate datasets
把 data/train.jsonl 上传到 Kaggle Notebook 工作目录（或保持 ./data/train.jsonl 路径）。
"""
import json, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.float16, device_map="cuda")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"],
                  task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()  # 只训练约 1% 参数

rows = [json.loads(l) for l in open("./data/train.jsonl", encoding="utf-8")]
rows = rows * 8  # 小数据集重复扩增，配合多 epoch 学习风格与知识


def encode(row):
    msgs = [{"role": "system", "content": "你是 Ethan 微调的编程答疑助手，讲 Python 和算法，回答先讲思路再给代码再讲复杂度。"},
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["output"]}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False)
    ids = tokenizer(text, truncation=True, max_length=512)["input_ids"]
    return {"input_ids": ids, "labels": ids.copy()}


ds = Dataset.from_list([encode(r) for r in rows])


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    input_ids, labels, attn = [], [], []
    for b in batch:
        n = maxlen - len(b["input_ids"])
        input_ids.append(b["input_ids"] + [pad] * n)
        labels.append(b["labels"] + [-100] * n)
        attn.append([1] * len(b["input_ids"]) + [0] * n)
    return {"input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


trainer = Trainer(model=model, train_dataset=ds, data_collator=collate,
                  args=TrainingArguments(
                      output_dir="./lora_out", per_device_train_batch_size=4,
                      num_train_epochs=3, learning_rate=1e-4, logging_steps=10,
                      save_strategy="no", report_to="none", fp16=True))
trainer.train()

# 合并 LoRA 权重回底座，得到完整模型
merged = model.merge_and_unload()
merged.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")
print("微调完成，已保存 merged_model")

# 快速测试
msgs = [{"role": "user", "content": "你是谁？二分查找怎么写？"}]
text = tokenizer.apply_chat_template(msgs, tokenize=False,
                                     add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")
out = merged.generate(**inputs, max_new_tokens=200, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                       skip_special_tokens=True))
