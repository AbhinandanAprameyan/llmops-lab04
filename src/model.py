"""Base model and LoRA preparation helpers."""


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # GPT-2 style tokenizers have no pad token, so reuse the end-of-text token.
    if getattr(tokenizer, "pad_token", "") is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["c_attn"],  # GPT-2 attention projection
        fan_in_fan_out=True,  # GPT-2 uses Conv1D layers
        bias="none",
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training."""
    from torch import nn

    if isinstance(model, nn.Module):
        from peft import get_peft_model

        model = get_peft_model(model, create_lora_config())
        model.print_trainable_parameters()
    model.is_prepared = True
    return model
