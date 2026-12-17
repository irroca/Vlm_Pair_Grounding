"""Qwen3-VL with explicit per-rank placement and lazy training dependencies."""

import re

from ..inference.active_zoom import Completion


def unwrap(model):
    """Access policy-specific APIs without bypassing DDP on training forwards."""
    return getattr(model, "module", model)


def lora_options(model, preset):
    rank = {"lang_attn_r8": 8, "lang_full_r16": 16, "multimodal_r16": 16}[preset]
    language = r".*language_model\.layers\.\d+\.self_attn\.[qkvo]_proj"
    if rank == 16:
        language += r"|.*language_model\.layers\.\d+\.mlp\.(gate|up|down)_proj"
    vision = r".*visual\.blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])"
    merger = r".*visual\.(merger|deepstack_merger_list\.\d+)\.linear_fc[12]"
    modules = [
        n.removesuffix(".weight")
        for n, _ in unwrap(model).named_parameters()
        if n.endswith(".weight")
    ]
    targets = []
    for pattern in [language, vision, merger] if preset == "multimodal_r16" else [language]:
        selected = [n for n in modules if re.fullmatch(pattern, n)]
        if not selected:
            raise ValueError(f"No matching Qwen modules for {pattern}")
        targets.extend(selected)
    return dict(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=targets,
        task_type="CAUSAL_LM",
    )


def attach(base, sft, adapter_factory, loader):
    """The frozen reference is the BF16 base AFTER merging the SFT adapter."""
    base = unwrap(base)
    if sft:
        base = unwrap(loader(base, sft)).merge_and_unload()
    return adapter_factory(base)


def configure_training(model, checkpointing):
    policy = unwrap(model)
    if checkpointing:
        if hasattr(policy, "enable_input_require_grads"):
            policy.enable_input_require_grads()
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    policy.config.use_cache = False
    policy.train()


def load(
    model_path,
    device,
    *,
    min_tokens=64,
    max_tokens=384,
    attention="sdpa",
    sft=None,
    adapter=None,
    preset=None,
    checkpointing=True,
):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not 0 < min_tokens <= max_tokens:
        raise ValueError("Invalid token budget")
    if attention not in ("sdpa", "flash_attention_2"):
        raise ValueError(attention)
    proc = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    proc.image_processor.size = {
        "shortest_edge": min_tokens * 32**2,
        "longest_edge": max_tokens * 32**2,
    }
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation=attention
    ).to(device)
    if sft or adapter or preset:
        from peft import LoraConfig, PeftModel, get_peft_model

        def wrap(base):
            if preset:
                if adapter:
                    raise ValueError("A fresh adapter requires a separate output path")
                return get_peft_model(base, LoraConfig(**lora_options(base, preset)))
            return PeftModel.from_pretrained(base, adapter) if adapter else base

        model = attach(model, sft, wrap, PeftModel.from_pretrained)
    if preset:
        configure_training(model, checkpointing)
    else:
        model.eval()
    return model, proc


def encode(proc, requests, *, generate=True):
    texts = [
        proc.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=generate)
        for req in requests
    ]
    images = [im for req in requests for im in req.images]
    return proc(text=texts, images=images, padding=True, return_tensors="pt")


def visual_token_ids(model):
    """The environment alone can add images. Suppress the same IDs during replay."""
    config = getattr(unwrap(model), "config", None)
    fields = ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
    return [value for key in fields if (value := getattr(config, key, None)) is not None]


def generator(model, proc, device, *, temperature=0.0, max_new_tokens=160):
    import torch

    model = unwrap(model)
    tokenizer = proc.tokenizer

    @torch.no_grad()
    def generate(requests):
        padding = getattr(tokenizer, "padding_side", None)
        training = getattr(model, "training", False)
        try:
            if padding is not None:
                tokenizer.padding_side = "left"
            # Transformers only checkpoints layers in training mode.
            if training:
                model.eval()
            return rollout(requests)
        finally:
            if padding is not None:
                tokenizer.padding_side = padding
            if training:
                model.train()

    def rollout(requests):
        batch = encode(proc, requests).to(device)
        dtype = getattr(model, "dtype", None)
        if dtype is not None and "pixel_values" in batch:
            batch["pixel_values"] = batch["pixel_values"].to(dtype=dtype)
        sampling = temperature > 0
        opts = dict(
            do_sample=sampling,
            temperature=temperature if sampling else None,
            top_k=0 if sampling else None,
            top_p=1.0 if sampling else None,
            repetition_penalty=1.0,
            suppress_tokens=visual_token_ids(model),
        )
        output = model.generate(
            **batch,
            **opts,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        generated = output[:, batch.input_ids.shape[1] :].tolist()
        visual = batch.input_ids == proc.image_token_id
        if "attention_mask" in batch:
            visual &= batch["attention_mask"].bool()
        visual = visual.sum(1).tolist()
        stops = model.generation_config.eos_token_id
        stops = {stops} if isinstance(stops, int) else set(stops or [])
        results = []
        for ids, n in zip(generated, visual, strict=True):
            for j, token in enumerate(ids):
                if token in stops:
                    ids = ids[: j + 1]
                    break
            text = tokenizer.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            results.append(Completion(text, tuple(ids), n))
        return results

    return generate
