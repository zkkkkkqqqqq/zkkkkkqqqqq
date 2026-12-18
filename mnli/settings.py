import sys
from pathlib import Path

GLUE = Path(__file__).resolve().parent / "glue"
PYTHON = Path(sys.executable)
MODEL = "FacebookAI/roberta-base"

OPTIONS = [
    "--model_name_or_path", str(MODEL), "--task_name", "mnli", "--use_local",
    "--data_dir", str(GLUE / "data"), "--use_lora", "--target_modules", "query,value",
    "--lora_rank", "8", "--lora_alpha", "8", "--max_seq_length", "128",
    "--per_device_train_batch_size", "16", "--gradient_accumulation_steps", "2",
    "--per_device_eval_batch_size", "8", "--num_train_epochs", "5", "--fp16",
    "--lr_scheduler_type", "linear", "--adam_beta1", "0.9", "--adam_beta2", "0.99",
    "--adam_epsilon", "1e-8", "--ignore_mismatched_sizes",
]
