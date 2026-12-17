"""Assistant-only supervision on the expanded Qwen chat template."""

from ..data.trajectories import demonstrate, open_image
from ..models.qwen3vl import encode


def assistant_labels(ids, header, end, ignored):
    labels = [-100] * len(ids)
    i = 0
    while i < len(ids):
        if ids[i : i + len(header)] != header:
            i += 1
            continue
        start = i + len(header)
        i = ids.index(end, start) + 1
        labels[start:i] = [x if x not in ignored else -100 for x in ids[start:i]]
    return labels


def batch(proc, rows, device):
    import torch

    dialogues = [demonstrate(row, open_image(row)) for row in rows]
    inputs = encode(proc, dialogues, generate=False)
    tokenizer = proc.tokenizer
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    labels = []
    for ids, d in zip(inputs.input_ids.tolist(), dialogues, strict=True):
        target = assistant_labels(ids, header, end, {proc.image_token_id, tokenizer.pad_token_id})
        if target.count(end) != len(d.messages) // 2:
            raise ValueError("Unexpected assistant spans in Qwen template")
        labels.append(target)
    inputs["labels"] = torch.tensor(labels)
    return inputs.to(device)


def train(config):
    from .common import Trainer

    trainer = Trainer(config)
    c = trainer.options
    acc = trainer.acc
    model = trainer.model
    for step in range(1, c["max_steps"] + 1):
        loss = 0.0
        for j in range(c["accumulation"]):
            with trainer.sync(j == c["accumulation"] - 1):
                inputs = batch(trainer.proc, next(trainer.data), acc.device)
                value = model(**inputs, use_cache=False).loss / c["accumulation"]
                acc.backward(value)
                loss += value.detach().item()
        metrics = dict(loss=loss)
        trainer.finish(
            step, metrics, validate=step % c["eval_every"] == 0 or step == c["max_steps"]
        )
