"""Opt-in CPU-only local causal LM for the book candidate protocol."""
import time

from src.books.abstractive import INSTRUCTION
from src.core.local_model_assets import verify_locked_snapshot


class GenerationBudget:
    """Reserve the actual framed input and maximum completion before each call."""

    def __init__(self, *, total=8192, context=4096, calls=16):
        for value, cap in ((total, 1_000_000), (context, 8192), (calls, 128)):
            if type(value) is not int or not 1 <= value <= cap:
                raise ValueError("Invalid local generation budget")
        self.total, self.context, self.calls = total, context, calls
        self.reserved = self.input_tokens = self.output_tokens = self.dispatched = 0

    def reserve(self, inputs, outputs):
        if (type(inputs) is not int or type(outputs) is not int
                or inputs <= 0 or not 1 <= outputs <= 1024
                or inputs + outputs > self.context
                or self.reserved + inputs + outputs > self.total
                or self.dispatched >= self.calls):
            raise ValueError("Local generation budget exceeded")
        self.reserved += inputs + outputs
        self.input_tokens += inputs
        self.dispatched += 1

    def finish(self, actual, limit):
        if type(actual) is not int or not 1 <= actual <= limit:
            raise ValueError("Invalid local completion token count")
        self.output_tokens += actual

    def report(self):
        return {"actual_input_tokens": self.input_tokens,
                "actual_output_tokens": self.output_tokens,
                "reserved_tokens": self.reserved, "dispatched_calls": self.dispatched}


class LocalBookGenerator:
    """Trusted private snapshot only; single worker, no tools or network calls.

    All files must match an operator-approved SHA256 manifest. CPU FP32 greedy
    decoding, no remote model code, no retries. Timeout is cooperative; external
    process isolation is needed for a hard deadline. Budget includes actual chat
    template overhead; the upstream protocol counts raw text separately.
    """

    def __init__(self, model_dir, revision, manifest, *, budget=None, timeout=60):
        if type(timeout) is not int or not 1 <= timeout <= 120:
            raise ValueError("Invalid local timeout")
        if budget is not None and not isinstance(budget, GenerationBudget):
            raise ValueError("Invalid generation budget")
        self.manifest = verify_locked_snapshot(model_dir, revision, manifest)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True,
                                                       trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.float32).eval()
        if self.model.config.model_type != "qwen2" or self.model.config.is_encoder_decoder:
            raise ValueError("Unsupported pilot architecture")
        self.budget = budget or GenerationBudget()
        self.timeout = timeout

    def count_units(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False, truncation=False))

    def __call__(self, request, max_output_units):
        import torch

        if not isinstance(request, str) or not 0 < len(request) <= 65536:
            raise ValueError("Invalid local request")
        if type(max_output_units) is not int or not 1 <= max_output_units <= 1024:
            raise ValueError("Invalid local output cap")
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": INSTRUCTION},
             {"role": "user", "content": request}],
            tokenize=False, add_generation_prompt=True)
        batch = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False,
                               truncation=False)
        inputs = batch["input_ids"].shape[-1]
        if inputs + max_output_units > self.model.config.max_position_embeddings:
            raise ValueError("Model context exceeded")
        self.budget.reserve(inputs, max_output_units)
        started = time.monotonic()
        with torch.inference_mode():
            result = self.model.generate(**batch, do_sample=False,
                                         max_new_tokens=max_output_units,
                                         max_time=float(self.timeout),
                                         pad_token_id=self.tokenizer.eos_token_id)
        completion = result[0, inputs:]
        self.budget.finish(len(completion), max_output_units)
        if time.monotonic() - started >= self.timeout:
            raise TimeoutError("Local generation deadline exceeded")
        return self.tokenizer.decode(completion, skip_special_tokens=True)
