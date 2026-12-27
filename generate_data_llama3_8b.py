import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

from pool import POOL, build_messages, format_prompt

torch.set_default_device("cuda")

dataset = load_dataset("voidful/prompt-pool-eval")

tokenizer = AutoTokenizer.from_pretrained("unsloth/llama-3-8b-Instruct-bnb-4bit")
model = AutoModelForCausalLM.from_pretrained("unsloth/llama-3-8b-Instruct-bnb-4bit")
terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>")
]

def get_pool_responses(item, max_tokens=2048):
    result_dict = {}
    for i in POOL:
        messages = build_messages(format_prompt(i, item["question"]))
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(model.device)
        begin_gen_pos = inputs.shape[1]
        outputs = model.generate(inputs, max_new_tokens=max_tokens, do_sample=False)
        text = tokenizer.batch_decode(outputs[:, begin_gen_pos:-1])[0]
        result_dict[i] = text
    item['llama_8b'] = json.dumps(result_dict, ensure_ascii=False)
    return item


dataset = dataset.map(get_pool_responses)
dataset.save_to_disk("prompt-pool-eval-llama-8b")
