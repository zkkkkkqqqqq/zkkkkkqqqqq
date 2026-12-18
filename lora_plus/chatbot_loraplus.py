# %% Step1 导入相关包
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments, Trainer, set_seed
from pathlib import Path

set_seed(42)
lr_ratio = 16
root = Path(__file__).resolve().parent

# %% Step2 加载数据集
data_path = root / "data/alpaca_data_zh"
ds = Dataset.load_from_disk(str(data_path))
print(ds)

# %% Step3 数据集预处理
tokenizer = AutoTokenizer.from_pretrained("Langboat/bloom-1b4-zh")

def process_func(example):
    MAX_LENGTH = 256
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer("\n".join(["Human: " + example["instruction"], example["input"]]).strip() + "\n\nAssistant: ")
    response = tokenizer(example["output"] + tokenizer.eos_token)
    input_ids = instruction["input_ids"] + response["input_ids"]
    attention_mask = instruction["attention_mask"] + response["attention_mask"]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"]
    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

tokenized_ds = ds.map(process_func, remove_columns=ds.column_names)
print(tokenizer.decode(tokenized_ds[1]["input_ids"]))
print(tokenizer.decode(list(filter(lambda x: x != -100, tokenized_ds[1]["labels"]))))

# 去掉截断后没有回答的样本，先用相同的 5000 条数据做实验
tokenized_ds = tokenized_ds.filter(lambda x: any(i != -100 for i in x["labels"]))
tokenized_ds = tokenized_ds.shuffle(seed=42).select(range(min(5000, len(tokenized_ds))))
tokenized_ds = tokenized_ds.train_test_split(test_size=0.05, seed=42)
print(tokenized_ds)

# %% Step4 创建模型
import torch

model = AutoModelForCausalLM.from_pretrained("Langboat/bloom-1b4-zh", torch_dtype=torch.float16)

for name, parameter in model.named_parameters():
    print(name)

# %% PEFT Step1 配置文件
from peft import LoraConfig, TaskType, get_peft_model

config = LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=".*2.*query_key_value")
print(config)

# %% PEFT Step2 创建模型
model = get_peft_model(model, config)

for name, parameter in model.named_parameters():
    print(name)

model.print_trainable_parameters()

# %% Step5 配置训练参数
output_dir = root / ("chatbot_lora" if lr_ratio == 1 else "chatbot_loraplus")

args = TrainingArguments(
    output_dir=str(output_dir),
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=500,
    learning_rate=5e-5,
    num_train_epochs=1,
    seed=42,
    report_to="none"
)

# %% 创建优化器
from peft.optimizers import create_loraplus_optimizer

model = model.cuda()

optimizer = create_loraplus_optimizer(
    model=model,
    optimizer_cls=torch.optim.AdamW,
    lr=args.learning_rate,
    loraplus_lr_ratio=lr_ratio
)

for group in optimizer.param_groups:
    print(group["lr"], len(group["params"]))

# %% Step6 创建训练器
trainer = Trainer(
    model=model,
    args=args,
    tokenizer=tokenizer,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["test"],
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    optimizers=(optimizer, None)
)

# %% Step7 模型训练
torch.cuda.reset_peak_memory_stats()
train_result = trainer.train()
train_result.metrics["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1024 ** 2
train_result.metrics["lr_ratio"] = lr_ratio
print(train_result.metrics)

eval_result = trainer.evaluate()
print(eval_result)

trainer.save_model(args.output_dir)
trainer.save_state()
trainer.save_metrics("train", train_result.metrics)
trainer.save_metrics("eval", eval_result)
