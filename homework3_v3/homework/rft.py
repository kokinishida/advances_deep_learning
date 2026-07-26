from .base_llm import BaseLLM
from .data import Dataset
from .sft import TokenizedDataset, test_model


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "rft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def format_example(question: str, correct_answer: float, reasoning: str) -> dict[str, str]:
    """
    Unlike SFT's bare `<answer>{answer}</answer>` target, each data/rft.json entry already
    stores a full CoT reasoning trace ending in the <answer></answer> tag (see datagen.py) --
    that reasoning is what we train the model to reproduce.
    """
    return {"question": question, "answer": reasoning}


def train_model(
    output_dir: str = "homework/rft_model",
    **kwargs,
):
    # Reuse much of the SFT code here
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    llm = BaseLLM()

    # Reasoning traces are longer/more varied than SFT's bare answers, so use a slightly larger
    # adapter (r=12 vs SFT's r=8): ~26 MB, leaving headroom under the 50MB submission cap
    # alongside the SFT adapter.
    lora_config = LoraConfig(
        r=12,
        lora_alpha=48,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )
    llm.model = get_peft_model(llm.model, lora_config)
    llm.model.print_trainable_parameters()

    if llm.device == "cuda":
        # Works around a gradient_checkpointing bug that otherwise drops gradients for LoRA params.
        llm.model.enable_input_require_grads()

    train_dataset = TokenizedDataset(llm.tokenizer, Dataset("rft"), format_example)

    training_args = TrainingArguments(
        output_dir=output_dir,
        logging_dir=output_dir,
        report_to="tensorboard",
        gradient_checkpointing=True,
        per_device_train_batch_size=32,
        num_train_epochs=5,
        learning_rate=2e-4,
        save_strategy="no",
        logging_steps=10,
        **kwargs,
    )

    trainer = Trainer(
        model=llm.model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()

    trainer.save_model(output_dir)
    test_model(output_dir)


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
