# %% Step1 导入相关包
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# %% Step2 选择模型
lr_ratio = 16  # 1 为 LoRA，16 为 LoRA+
root = Path(__file__).resolve().parent

if lr_ratio == 1:
    model_id = root / "chatbot_lora"
elif lr_ratio == 16:
    model_id = root / "chatbot_loraplus"
else:
    raise ValueError("lr_ratio 只能设置为 1 或 16")

if not (model_id / "adapter_config.json").is_file():
    raise FileNotFoundError(f"未找到 {model_id} 下的适配器，请先完成对应的训练。")

# %% Step3 加载模型
model = AutoModelForCausalLM.from_pretrained("Langboat/bloom-1b4-zh", torch_dtype=torch.float16)
tokenizer = AutoTokenizer.from_pretrained("Langboat/bloom-1b4-zh")

p_model = PeftModel.from_pretrained(model, model_id=str(model_id))
p_model = p_model.cuda()
p_model.eval()
print("当前模型", model_id.name)

# %% Step4 模型推理
while True:
    question = input("Human（直接回车退出）: ").strip()
    if not question:
        break

    ipt = tokenizer("Human: {}\n{}".format(question, "").strip() + "\n\nAssistant: ", return_tensors="pt").to(p_model.device)
    with torch.inference_mode():
        answer = p_model.generate(**ipt, max_new_tokens=128, do_sample=False)

    answer = tokenizer.decode(answer[0, ipt["input_ids"].shape[1]:], skip_special_tokens=True)
    print("Assistant:", answer)
