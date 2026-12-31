"""Ask a local Qwen checkpoint to route one verification request."""

import argparse
import json
from pathlib import Path

from emobind import select_question
from emobind.science import PEOPLE


def local_reader(checkpoint, device="cpu"):
    """Load only local files. Forward passes use the final prompt position."""
    if not checkpoint.is_dir():
        raise ValueError("pass a local model directory with --checkpoint")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise SystemExit("This optional example requires torch and transformers.") from error

    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    letter_ids = {}
    for ch in "ABC":
        encoded = tok.encode(ch, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"expected {ch} to be a single token")
        letter_ids[ch] = encoded[0]
    if len(set(letter_ids.values())) != 3:
        raise ValueError("the requested letters need distinct token IDs")
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    if model.config.model_type not in {"qwen2", "qwen3"}:
        raise ValueError("this adapter expects a Qwen2.5 or Qwen3 text checkpoint")

    @torch.inference_mode()
    def read(messages, letters):
        ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        x = ids.to(device)
        h = model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
        state = h.last_hidden_state[0, -1].float()
        weights = model.lm_head.weight[[letter_ids[ch] for ch in letters]].float()
        return torch.nn.functional.linear(state, weights).tolist()

    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("panel.json"))
    parser.add_argument("--rule", choices=("joint", "local"), default="joint")
    parser.add_argument("--tie-draw", type=float, default=0.5)
    args = parser.parse_args()
    panel = json.loads(args.input.read_text(encoding="utf-8"))
    reader = local_reader(args.checkpoint, args.device)
    out = select_question(
        panel["stems"], panel["threads"], reader, rule=args.rule, tie_draw=args.tie_draw
    )
    print(
        json.dumps(
            {
                "reader_calls": out.calls,
                "minority_thread": out.minority_thread,
                "author_votes": None
                if out.author_votes is None
                else dict(zip(PEOPLE, out.author_votes.tolist())),
                "request_probabilities": dict(zip(PEOPLE, out.probabilities.tolist())),
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
