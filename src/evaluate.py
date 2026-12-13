"""Evaluation helpers for base and fine-tuned models."""

import re
from pathlib import Path

from . import config
from .data import format_prompt, load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    base_model = load_base_model(model_name)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()

    tokenizer_source = (
        adapter_path
        if (Path(adapter_path) / "tokenizer_config.json").exists()
        else model_name
    )
    tokenizer = load_tokenizer(tokenizer_source)
    return model, tokenizer


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    inputs = tokenizer(format_prompt(text), return_tensors="pt")
    prompt_length = len(inputs["input_ids"][0])
    output_ids = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    # Decode only the newly generated tokens, not the prompt.
    generated = tokenizer.decode(
        output_ids[0][prompt_length:], skip_special_tokens=True
    )
    words = re.findall(r"[a-z]+", generated.lower())
    return words[0] if words else ""


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    predictions = []
    correct = 0
    for example in test_data:
        try:
            predicted = predict(model, tokenizer, example["text"])
        except Exception:  # a failed generation counts as an incorrect answer
            predicted = ""
        expected = example["label"].strip().lower()
        is_correct = predicted == expected
        correct += int(is_correct)
        predictions.append(
            {
                "text": example["text"],
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
            }
        )

    total = len(test_data)
    return {
        "total_examples": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total else 0.0,
        "predictions": predictions,
    }


def print_report(title, result):
    """Print an evaluation result in a readable format."""
    print(f"\n{title}")
    print(f"Accuracy: {result['accuracy']:.0%} "
          f"({result['correct_predictions']}/{result['total_examples']})")
    for row in result["predictions"]:
        mark = "OK " if row["correct"] else "MISS"
        print(f"  [{mark}] expected={row['expected']:<15} "
              f"predicted={row['predicted'] or '-':<15} {row['text']}")


if __name__ == "__main__":
    test_data = load_dataset(config.TEST_PATH)

    base_tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model = load_base_model(config.MODEL_NAME)
    print_report("Base Model", evaluate_model(base_model, base_tokenizer, test_data))

    model, tokenizer = load_finetuned_model(config.MODEL_NAME, config.OUTPUT_DIR)
    print_report("Fine-Tuned Model", evaluate_model(model, tokenizer, test_data))
