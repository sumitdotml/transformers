"""Visualizations generated with the help of Claude Sonnet 3.7."""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from cache import RollingBufferCache


def main(output_dir="illustrations"):
    batch_size = 1
    num_heads = 1
    head_dim = 6
    buffer_size = 3

    plt.style.use("seaborn-v0_8-whitegrid")

    cache = RollingBufferCache(buffer_size=buffer_size, kv_dim=head_dim)

    window_states = []
    current_seq_lens = []

    # filling the buffer exactly with 3 tokens
    seq_len_1 = 3
    current_seq_len_1 = seq_len_1

    k1 = torch.zeros(batch_size, num_heads, seq_len_1, head_dim)
    v1 = torch.zeros(batch_size, num_heads, seq_len_1, head_dim)

    # giving token n the value n / 10, so that it can be recognized in the buffer
    for i in range(seq_len_1):
        k1[0, 0, i] = torch.tensor([i + 1, i + 1, i + 1, i + 1, i + 1, i + 1]) * 0.1
        v1[0, 0, i] = torch.tensor([i + 1, i + 1, i + 1, i + 1, i + 1, i + 1]) * -0.1

    k_window1, v_window1 = cache.update(k1, v1, current_seq_len_1)

    window_states.append(k_window1[0, 0, :, 0].clone().numpy())
    current_seq_lens.append(current_seq_len_1)

    # adding 2 more tokens, which overwrite tokens 1 and 2
    seq_len_2 = 2
    current_seq_len_2 = current_seq_len_1 + seq_len_2

    k2 = torch.zeros(batch_size, num_heads, seq_len_2, head_dim)
    v2 = torch.zeros(batch_size, num_heads, seq_len_2, head_dim)

    for i in range(seq_len_2):
        pos = seq_len_1 + i  # 3, 4
        k2[0, 0, i] = (
            torch.tensor([pos + 1, pos + 1, pos + 1, pos + 1, pos + 1, pos + 1]) * 0.1
        )
        v2[0, 0, i] = (
            torch.tensor([pos + 1, pos + 1, pos + 1, pos + 1, pos + 1, pos + 1]) * -0.1
        )

    k_window2, v_window2 = cache.update(k2, v2, current_seq_len_2)

    window_states.append(k_window2[0, 0, :, 0].clone().numpy())
    current_seq_lens.append(current_seq_len_2)

    # adding 1 more token, which overwrites token 3
    seq_len_3 = 1
    current_seq_len_3 = current_seq_len_2 + seq_len_3

    k3 = torch.zeros(batch_size, num_heads, seq_len_3, head_dim)
    v3 = torch.zeros(batch_size, num_heads, seq_len_3, head_dim)

    pos = seq_len_1 + seq_len_2  # 5
    k3[0, 0, 0] = (
        torch.tensor([pos + 1, pos + 1, pos + 1, pos + 1, pos + 1, pos + 1]) * 0.1
    )
    v3[0, 0, 0] = (
        torch.tensor([pos + 1, pos + 1, pos + 1, pos + 1, pos + 1, pos + 1]) * -0.1
    )

    k_window3, v_window3 = cache.update(k3, v3, current_seq_len_3)

    window_states.append(k_window3[0, 0, :, 0].clone().numpy())
    current_seq_lens.append(current_seq_len_3)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Sliding Window Evolution (Logical View)", fontsize=18)

    for i, (pass_idx, ax) in enumerate(zip(range(3), axes)):
        tokens_processed = current_seq_lens[pass_idx]
        window = window_states[pass_idx]
        window_size = len(window)

        data = np.zeros((2, tokens_processed))
        mask = np.zeros((2, tokens_processed), dtype=bool)

        # showing all tokens in row 0
        for j in range(tokens_processed):
            data[0, j] = j + 1

        # showing only the tokens in the window in row 1
        for j in range(tokens_processed):
            if tokens_processed - j <= window_size:
                data[1, j] = j + 1
            else:
                mask[1, j] = True

        cmap = plt.cm.viridis
        cmap.set_bad("lightgray")

        masked_data = np.ma.array(data, mask=mask)
        ax.matshow(masked_data, cmap=cmap, aspect="auto")

        ax.set_yticks([0, 1])
        ax.set_yticklabels(["All Tokens", "Window Tokens"], fontsize=13)

        ax.set_xticks(range(tokens_processed))
        ax.set_xticklabels(
            [f"Token {j+1}" for j in range(tokens_processed)], fontsize=12
        )

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        window_start = max(0, tokens_processed - window_size)
        window_end = tokens_processed - 1
        title = f"Pass {i+1}: Window [{window_start+1}-{window_end+1}]"
        ax.set_title(title, fontsize=15, pad=10)

        ax.set_xticks(np.arange(-0.5, tokens_processed), minor=True)
        ax.set_yticks(np.arange(-0.5, 2), minor=True)
        ax.grid(which="minor", color="black", linestyle="-", linewidth=1)

        for row in range(2):
            for col in range(tokens_processed):
                if not mask[row, col]:
                    ax.text(
                        col,
                        row,
                        f"{data[row, col]:.0f}",
                        ha="center",
                        va="center",
                        color="white",
                        fontweight="bold",
                        fontsize=14,
                    )

        if i == 0:
            ax.text(
                -0.1,
                -0.2,
                "Initial buffer fill",
                transform=ax.transAxes,
                fontsize=12,
                ha="left",
                va="top",
            )
        elif i == 1:
            ax.text(
                -0.1,
                -0.2,
                "Window slides as new tokens arrive",
                transform=ax.transAxes,
                fontsize=12,
                ha="left",
                va="top",
            )
        else:
            ax.text(
                -0.1,
                -0.2,
                "Oldest tokens fall out of window",
                transform=ax.transAxes,
                fontsize=12,
                ha="left",
                va="top",
            )

    explanation = (
        "The sliding window attention mechanism allows each token to attend only to a fixed-size\n"
        "window of the most recent tokens. This provides O(N·W) complexity instead of O(N²),\n"
        "making it more efficient for processing long sequences."
    )

    plt.tight_layout(rect=[0, 0.14, 1, 0.95])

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

    output_file = os.path.join(output_dir, "sliding_window_evolution.png")
    plt.savefig(output_file, dpi=200)
    print(f"Visualization saved as '{output_file}'")
    print("\nVisualization created successfully!")


if __name__ == "__main__":
    main()
