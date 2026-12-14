from pathlib import Path
import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from task import prompt

DEFAULT_MODEL = "models/Qwen3-VL-4B-Instruct"


def setup(model_path, budget, adapter=None):
    torch.set_num_threads(3)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    if budget < 64:
        raise ValueError("budget must be >=64")
    proc.image_processor.size = dict(
        shortest_edge=64 * 32 * 32, longest_edge=budget * 32 * 32
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": "cuda:0"},
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval(), proc


def messages(row, mode):
    content = [] if mode == "blind" else [{"type": "image"}]
    content.append({"type": "text", "text": prompt(row, mode)})
    return [{"role": "user", "content": content}]


def read_image(row, images):
    with Image.open(Path(images) / f"{row['id']}.jpg") as src:
        img = src.convert("RGB")
    return ImageOps.mirror(img) if row["flip"] else img


def inputs(proc, rows, mode, images):
    text = [
        proc.apply_chat_template(
            messages(r, mode), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    pictures = None if mode == "blind" else [read_image(r, images) for r in rows]
    return proc(text=text, images=pictures, padding=True, return_tensors="pt").to(
        "cuda"
    )


def tokens(batch):
    if "image_grid_thw" not in batch:
        return [0] * len(batch["input_ids"])
    return (batch["image_grid_thw"].prod(-1) // 4).tolist()


@torch.inference_mode()
def generate(model, proc, batch, mode, sample=False):
    opts = (
        dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
        if sample
        else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    )
    out = model.generate(
        **batch,
        **opts,
        max_new_tokens=96 if mode == "grounded" else 8,
        pad_token_id=proc.tokenizer.pad_token_id,
        use_cache=True,
    )
    ids = out[:, batch["input_ids"].shape[1] :]
    return proc.batch_decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ), ids
