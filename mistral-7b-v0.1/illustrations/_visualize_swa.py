"""Visualizations generated with the help of Claude Sonnet 3.7."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from mask import SlidingWindowMask


def main(output_dir="illustrations"):
    print("\n=== SLIDING WINDOW ATTENTION VISUALIZATION ===\n")

    window_size = 4
    sequence_length = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mask_generator = SlidingWindowMask(sliding_window=window_size)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    fig.suptitle("Sliding Window Attention", fontsize=18, y=0.98)

    full_attention = torch.zeros((sequence_length, sequence_length))
    for i in range(sequence_length):
        for j in range(i + 1):
            full_attention[i, j] = 1

    axes[0].imshow(full_attention, cmap="Blues", vmin=0, vmax=1)
    axes[0].set_title(
        f"Full Attention (Sequence Length = {sequence_length})", fontsize=14
    )
    axes[0].set_xlabel("Key Position")
    axes[0].set_ylabel("Query Position")

    axes[0].set_xticks(np.arange(-0.5, sequence_length, 1), minor=True)
    axes[0].set_yticks(np.arange(-0.5, sequence_length, 1), minor=True)
    axes[0].grid(
        which="minor", color="#E5E5E5", linestyle="-", linewidth=0.3, alpha=0.2
    )

    axes[0].set_xticks(range(sequence_length))
    axes[0].set_yticks(range(sequence_length))
    axes[0].set_xticklabels([f"{j+1}" for j in range(sequence_length)])
    axes[0].set_yticklabels([f"{i+1}" for i in range(sequence_length)])

    sliding_window_attention = torch.zeros((sequence_length, sequence_length))

    # asking for the mask of one query at a time, as in decoding
    for pos in range(sequence_length):
        mask = mask_generator.get_mask(
            batch_size=1,
            q_len=1,
            kv_len=pos + 1,
            offset=pos,
            device=device,
        )

        mask_values = mask[0, 0, 0, :].cpu()

        for j in range(pos + 1):
            if mask_values[j] == 0:
                sliding_window_attention[pos, j] = 1

    axes[1].imshow(sliding_window_attention, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title(
        f"Sliding Window Attention (Window Size = {window_size})", fontsize=14
    )
    axes[1].set_xlabel("Key Position")
    axes[1].set_ylabel("Query Position")

    axes[1].set_xticks(np.arange(-0.5, sequence_length, 1), minor=True)
    axes[1].set_yticks(np.arange(-0.5, sequence_length, 1), minor=True)
    axes[1].grid(
        which="minor", color="#E5E5E5", linestyle="-", linewidth=0.3, alpha=0.2
    )

    axes[1].set_xticks(range(sequence_length))
    axes[1].set_yticks(range(sequence_length))
    axes[1].set_xticklabels([f"{j+1}" for j in range(sequence_length)])
    axes[1].set_yticklabels([f"{i+1}" for i in range(sequence_length)])

    explanation = (
        "Sliding Window Attention (SWA) limits each token to attend only to a fixed window of previous tokens.\n"
        f"In this example, each token can attend to itself and up to {window_size-1} previous tokens.\n"
        "This reduces computational complexity from O(n²) to O(n·w), enabling efficient processing of long sequences."
    )

    plt.tight_layout(rect=[0, 0.14, 1, 0.96])

    plt.figtext(
        0.5,
        0.02,
        explanation,
        ha="center",
        fontsize=13,
        bbox=dict(
            boxstyle="round",
            facecolor="white",
            alpha=0.8,
            edgecolor="lightgray",
            pad=1.0,
        ),
    )

    output_file = os.path.join(output_dir, "sliding_window_attention.png")
    plt.savefig(output_file, dpi=200, bbox_inches="tight")
    print(f"Visualization saved as '{output_file}'")

    print("\n=== ATTENTION PATTERNS ===")
    print("\nFull Attention:")
    for i in range(sequence_length):
        pattern = ""
        for j in range(sequence_length):
            if full_attention[i, j] == 1:
                pattern += "● "
            else:
                pattern += "○ "
        print(f"Token {i+1}: {pattern}")

    print("\nSliding Window Attention (W=4):")
    for i in range(sequence_length):
        pattern = ""
        for j in range(sequence_length):
            if sliding_window_attention[i, j] == 1:
                pattern += "● "
            else:
                pattern += "○ "
        print(f"Token {i+1}: {pattern}")

    print("\n=== DETAILED MASK TESTING ===")

    test_cases = [
        {"name": "Token 1", "q_len": 1, "kv_len": 1, "offset": 0},
        {"name": "Token 2", "q_len": 1, "kv_len": 2, "offset": 1},
        {"name": "Token 3", "q_len": 1, "kv_len": 3, "offset": 2},
        {"name": "Token 4", "q_len": 1, "kv_len": 4, "offset": 3},
        {"name": "Token 5", "q_len": 1, "kv_len": 5, "offset": 4},
        {"name": "Token 6", "q_len": 1, "kv_len": 6, "offset": 5},
        {"name": "Token 7", "q_len": 1, "kv_len": 7, "offset": 6},
        {"name": "Token 8", "q_len": 1, "kv_len": 8, "offset": 7},
    ]

    for tc in test_cases:
        mask = mask_generator.get_mask(
            batch_size=1,
            q_len=tc["q_len"],
            kv_len=tc["kv_len"],
            offset=tc["offset"],
            device=device,
        )

        mask_values = mask[0, 0, 0].cpu().numpy()
        mask_str = ""
        for j in range(tc["kv_len"]):
            if mask_values[j] == 0:
                mask_str += f"Token {j+1} "

        print(f"{tc['name']} can attend to: {mask_str}")

    print("\nVerification:")
    print(f"- Window size (W) = {window_size}")
    print(
        "- Each token should be able to attend to itself and up to (W-1) previous tokens"
    )
    print("- Tokens beyond position W should show a sliding window pattern")


if __name__ == "__main__":
    main()
