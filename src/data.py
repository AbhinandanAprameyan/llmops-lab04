"""Dataset loading, preparation, and tokenization helpers."""

import json

from . import config


def format_prompt(text):
    """Build the prompt shared by training and prediction."""
    return f"Issue: {text}\nLabel:"


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as file:
        raw_examples = json.load(file)
    if not isinstance(raw_examples, list):
        raise ValueError(f"{path} must contain a JSON list of examples")
    return [prepare_example(example) for example in raw_examples]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("each example must be a dictionary")
    text = example.get("text")
    label = example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("example 'text' must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("example 'label' must be a non-empty string")
    return {"text": text.strip(), "label": label.strip().lower()}


def tokenize_dataset(dataset, tokenizer, max_length=config.MAX_LENGTH):
    """Tokenize prepared examples with a Hugging Face tokenizer."""
    eos_token = getattr(tokenizer, "eos_token", None) or ""
    tokenized = []
    for example in dataset:
        example = prepare_example(example)
        full_text = f"{format_prompt(example['text'])} {example['label']}{eos_token}"
        encoded = tokenizer(
            full_text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded["attention_mask"])
        # Padding positions are ignored by the loss (-100).
        labels = [
            token if mask == 1 else -100
            for token, mask in zip(input_ids, attention_mask)
        ]
        tokenized.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
            }
        )
    return tokenized
