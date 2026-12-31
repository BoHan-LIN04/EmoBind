"""Recreate the first OpenBookQA test triple from the paper, without a model."""

import numpy as np
from .core import attribute


def main():
    # Qwen3-8B reader, Qwen2.5-7B verifier. Rows are Morgan, Riley and Taylor.
    # Anonymous heading order is plant reproduction, ethanol fuel, missing.
    scores = np.array(
        [
            [25.16964340209961, -18.812612533569336, 0.0],
            [14.313095092773438, -23.91409683227539, 0.0],
            [-5.093479156494141, 25.87320899963379, 0.0],
        ]
    )
    # P(choose Riley's question | attributed author of the negative reaction).
    choose_riley = np.array([0.026763461116339045, 0.9094639700023085, 0.247703071091235])
    scores_result = attribute(scores, blank=2)
    names = ("Morgan", "Riley", "Taylor")
    print("OpenBookQA | 1554, 1528, 1698 | missing heading on the disappointed message")
    print("Source       Local weight    Joint weight")
    for name, local, joint in zip(names, scores_result.local[:, 2], scores_result.joint[:, 2]):
        print(f"{name:9}    {local:10.2%}      {joint:10.2%}")
    prob_local = scores_result.local_votes[:, 2] @ choose_riley
    prob_joint = scores_result.joint_votes[:, 2] @ choose_riley
    print(f"Check Riley's question: {prob_local:.2%} (local), {prob_joint:.2%} (joint)")
    print(f"Mean log-score gain: {scores_result.gain:.6f} nats per message")


if __name__ == "__main__":
    main()
