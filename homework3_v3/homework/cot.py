from .base_llm import BaseLLM


class CoTModel(BaseLLM):
    def format_prompt(self, question: str) -> str:
        """
        Take a question and convert it into a chat template. The LLM will likely answer much
        better if you provide a chat template. self.tokenizer.apply_chat_template can help here
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You solve unit conversion word problems. Be concise. "
                    "Recall the exact conversion factor, do the multiplication in one short line, "
                    "then immediately give the final answer. "
                    "The final answer must be ONLY a plain number (no units, no words, no commas) "
                    "inside <answer></answer> tags, e.g. <answer>12.5</answer>. Never put units inside the tags."
                ),
            },
            {
                "role": "user",
                "content": "How many grams are there per 6 kg?",
            },
            {
                "role": "assistant",
                "content": "1 kg = 1000 g, so 6 kg = 6 * 1000 = <answer>6000</answer>",
            },
            {
                "role": "user",
                "content": "How many miles are there per 10 kilometers?",
            },
            {
                "role": "assistant",
                "content": "1 km = 0.621371 mi, so 10 km = 10 * 0.621371 = <answer>6.21371</answer>",
            },
            {
                "role": "user",
                "content": "How many seconds are there in 3 minutes?",
            },
            {
                "role": "assistant",
                "content": "1 min = 60 s, so 3 min = 3 * 60 = <answer>180</answer>",
            },
            {
                "role": "user",
                "content": "What does 4 KB equal in byte terms?",
            },
            {
                "role": "assistant",
                "content": "1 KB = 1000 bytes (decimal, not 1024), so 4 KB = 4 * 1000 = <answer>4000</answer>",
            },
            {
                "role": "user",
                "content": "How many feet are there per 2 yards?",
            },
            {
                "role": "assistant",
                "content": "1 yard = 3 ft, so 2 yards = 2 * 3 = <answer>6</answer>",
            },
            {
                "role": "user",
                "content": question,
            },
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load() -> CoTModel:
    return CoTModel()


def test_model():
    from .data import Dataset, benchmark

    testset = Dataset("valid")
    model = CoTModel()
    benchmark_result = benchmark(model, testset, 100)
    print(f"{benchmark_result.accuracy=}  {benchmark_result.answer_rate=}")


if __name__ == "__main__":
    from fire import Fire

    Fire({"test": test_model, "load": load})
