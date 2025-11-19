# infer.py

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_BASE = "microsoft/phi-2"
MODEL_ADAPTER = "outputs/sft"

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_BASE)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.float16,
        device_map={"": device.type},
    )

    model = PeftModel.from_pretrained(base_model, MODEL_ADAPTER)
    model.eval()
    return tokenizer, model


def generate_answer(tokenizer, model, prompt: str, max_new_tokens: int = 128):
    system_prefix = (
        "You are an honest, concise, machine-like assistant. "
        "Answer in the minimum words needed. "
        "If you don't know, say so directly.\n\n"
    )

    full_input = f"{system_prefix}User: {prompt}\nAssistant:"
    inputs = tokenizer(full_input, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.1,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Extract only the assistant part after "Assistant:"
    if "Assistant:" in full_text:
        answer = full_text.split("Assistant:")[-1].strip()
    else:
        answer = full_text.strip()
    return answer


if __name__ == "__main__":
    tokenizer, model = load_model()
    while True:
        try:
            user_inp = input("\nYou: ")
        except EOFError:
            break

        if not user_inp.strip():
            continue
        if user_inp.lower() in ["exit", "quit"]:
            break

        ans = generate_answer(tokenizer, model, user_inp)
        print(f"Model: {ans}")

