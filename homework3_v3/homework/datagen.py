import json
from pathlib import Path

from .cot import CoTModel
from .data import Dataset, is_answer_valid

# Larger model produces much more reliable CoT rollouts than the 360M model used elsewhere.
RFT_CHECKPOINT = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# How many questions to expand into (question * oversample) sequences per batched_generate call.
# Lower this if you hit an out-of-memory error, raise it if you have VRAM to spare -- the whole
# training set in one call needs 60+ GB of VRAM at oversample=20, so we chunk it instead.
QUESTION_BATCH_SIZE = 8


def generate_dataset(output_json: str, oversample: int = 10, temperature: float = 0.6):
    """
    Rejection-sample a chain-of-thought dataset for RFT.

    For every training question, draw `oversample` diverse CoT completions from a CoTModel and
    keep the first completion whose parsed <answer> matches the ground truth within tolerance.
    If none of the oversampled completions are correct, the question is dropped (and logged so
    the rejection can be diagnosed later).
    """
    model = CoTModel(checkpoint=RFT_CHECKPOINT)
    trainset = Dataset("train")

    questions = [trainset[i][0] for i in range(len(trainset))]
    correct_answers = [trainset[i][1] for i in range(len(trainset))]

    dataset = []
    rejections = []

    for start in range(0, len(questions), QUESTION_BATCH_SIZE):
        batch_questions = questions[start : start + QUESTION_BATCH_SIZE]
        batch_correct = correct_answers[start : start + QUESTION_BATCH_SIZE]

        # Never pass raw questions to batched_generate -- they must go through format_prompt first.
        prompts = [model.format_prompt(q) for q in batch_questions]
        completions = model.batched_generate(prompts, num_return_sequences=oversample, temperature=temperature)

        for question, correct_answer, candidates in zip(batch_questions, batch_correct, completions):
            attempts = []
            picked = None
            for candidate in candidates:
                parsed = model.parse_answer(candidate)
                is_nan = parsed != parsed
                valid = (not is_nan) and is_answer_valid(parsed, correct_answer)
                attempts.append(
                    {
                        "generation": candidate,
                        "parsed_answer": None if is_nan else parsed,
                        "reason": "accepted"
                        if valid
                        else ("missing_or_malformed_answer_tag" if is_nan else "incorrect_value"),
                    }
                )
                if valid and picked is None:
                    picked = candidate

            if picked is not None:
                dataset.append([question, correct_answer, picked.strip()])
            else:
                rejections.append({"question": question, "correct_answer": correct_answer, "attempts": attempts})

    print(
        f"Kept {len(dataset)}/{len(questions)} questions "
        f"({len(rejections)} rejected because none of {oversample} oversampled completions were correct)."
    )

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(dataset, f, indent=2)

    if rejections:
        rejection_log_path = output_path.with_suffix(".rejections.json")
        with rejection_log_path.open("w") as f:
            json.dump(rejections, f, indent=2)
        print(f"Wrote {len(rejections)} rejection(s) to {rejection_log_path} for debugging.")


if __name__ == "__main__":
    from fire import Fire

    Fire(generate_dataset)
