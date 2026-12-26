"""Visualizations generated with the help of Claude Sonnet 3.7."""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from cache import RollingBufferCache
import os
import matplotlib.colors as mcolors

BUFFER_SIZE = 3

TOKEN_COLORS = {
    1: "#FF6B6B",
    2: "#4ECDC4",
    3: "#7986CB",
    4: "#FFD166",
    5: "#C77DFF",
    6: "#56CFE1",
}


def visualize_pass(ax, title, physical_state, window_state, token_label, total_tokens):
    """
    Draws the buffer as a circle of slots, and below it the same tokens in reading order.

    Args:
        ax (matplotlib.axes.Axes): Axes to draw on.
        title (str): Title of the plot.
        physical_state (numpy.ndarray): One value per slot of the buffer.
        window_state (numpy.ndarray): The same values, oldest token first.
        token_label (List[int]): Token number in each slot.
        total_tokens (int): Number of tokens processed so far.
    """
    ax.set_xlim(-1.5, 9.5)
    ax.set_ylim(-5.5, 4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)

    ax.text(
        -1,
        1.5,
        "Physical\nBuffer",
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="center",
    )
    ax.text(
        -1,
        -3,
        "Logical\nWindow",
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="center",
    )

    circle = plt.Circle(
        (4, 1), 2.8, fill=False, edgecolor="black", linestyle="--", linewidth=2
    )
    ax.add_patch(circle)

    circle_bg = plt.Circle((4, 1), 2.8, fill=True, color="#F5F5F5", alpha=0.3, zorder=0)
    ax.add_patch(circle_bg)

    angles = np.linspace(0, 2 * np.pi, BUFFER_SIZE + 1)[:-1]

    for i in range(BUFFER_SIZE):
        angle = angles[i]
        x = 4 + 2.0 * np.cos(angle)
        y = 1 + 2.0 * np.sin(angle)

        token_id = token_label[i]
        color = TOKEN_COLORS[token_id]
        rect = Rectangle(
            (x - 0.8, y - 0.8),
            1.6,
            1.6,
            facecolor=color,
            alpha=0.8,
            edgecolor="black",
            linewidth=2,
            zorder=2,
        )
        ax.add_patch(rect)

        ax.text(
            x, y + 0.3, f"Slot {i}", ha="center", va="center", fontsize=12, zorder=3
        )
        ax.text(
            x,
            y - 0.1,
            f"Token {token_id}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            zorder=3,
        )

        value = physical_state[i]
        ax.text(
            x, y - 0.5, f"{value:.1f}", ha="center", va="center", fontsize=11, zorder=3
        )

    window_bg = Rectangle((1.5, -4.5), 5, 3, facecolor="#ECF6FF", alpha=0.3, zorder=0)
    ax.add_patch(window_bg)

    window_width = min(BUFFER_SIZE, total_tokens)
    window_spacing = 2.0

    for i in range(window_width):
        x = 4 - ((window_width - 1) / 2 - i) * window_spacing
        y = -3.0

        pos = total_tokens - window_width + i
        token_id = pos + 1

        physical_slot = token_label.index(token_id) if token_id in token_label else None
        color = TOKEN_COLORS[token_id]

        rect = Rectangle(
            (x - 0.8, y - 0.8),
            1.6,
            1.6,
            facecolor=color,
            alpha=0.8,
            edgecolor="black",
            linewidth=2,
            zorder=2,
        )
        ax.add_patch(rect)

        ax.text(
            x, y + 0.3, f"Pos {pos}", ha="center", va="center", fontsize=12, zorder=3
        )
        ax.text(
            x,
            y - 0.1,
            f"Token {token_id}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            zorder=3,
        )

        value = window_state[i]
        ax.text(
            x, y - 0.5, f"{value:.1f}", ha="center", va="center", fontsize=11, zorder=3
        )

        if physical_slot is not None:
            slot_angle = angles[physical_slot]
            slot_x = 4 + 2.0 * np.cos(slot_angle)
            slot_y = 1 + 2.0 * np.sin(slot_angle)

            arrow = FancyArrowPatch(
                (slot_x, slot_y - 0.9),
                (x, y + 0.9),
                connectionstyle="arc3,rad=-0.2",
                arrowstyle="-|>",
                color=mcolors.to_rgba(color, alpha=0.7),
                linewidth=2.0,
                zorder=1,
            )
            ax.add_patch(arrow)

    timeline_y = -4.8
    ax.axhline(
        y=timeline_y,
        xmin=0.05,
        xmax=0.95,
        color="black",
        linestyle="-",
        linewidth=2.5,
        zorder=1,
    )

    ax.text(
        1.0,
        -4.4,
        f"Buffer Size: {BUFFER_SIZE}",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold",
        zorder=2,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2),
    )

    spacing = 7.0 / (total_tokens + 2)
    for i in range(total_tokens + 1):
        x_pos = 1.0 + (i + 0.5) * spacing
        if i < total_tokens:
            ax.plot([x_pos], [timeline_y], "o", color="black", markersize=8, zorder=2)
            ax.text(
                x_pos,
                timeline_y - 0.4,
                f"{i}",
                ha="center",
                va="center",
                fontsize=11,
                zorder=2,
            )

    current_x = 1.0 + (total_tokens + 0.5) * spacing
    ax.plot([current_x], [timeline_y], "o", color="red", markersize=12, zorder=3)
    ax.text(
        current_x,
        timeline_y - 0.4,
        f"{total_tokens}",
        ha="center",
        va="center",
        fontsize=11,
        color="red",
        fontweight="bold",
        zorder=3,
    )

    ax.text(
        current_x + 0.7,
        timeline_y - 0.4,
        "Current",
        ha="left",
        va="center",
        fontsize=11,
        color="red",
        fontweight="bold",
        zorder=3,
    )


def main(output_dir="illustrations"):
    batch_size = 1
    num_heads = 1
    head_dim = 6

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(16, 22))

    cache = RollingBufferCache(buffer_size=BUFFER_SIZE, kv_dim=head_dim)

    physical_states = []
    window_states = []
    token_labels = []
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

    physical_states.append(cache.k_cache[0, 0, :, 0].clone().numpy())
    window_states.append(k_window1[0, 0, :, 0].clone().numpy())
    token_labels.append([1, 2, 3])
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

    physical_states.append(cache.k_cache[0, 0, :, 0].clone().numpy())
    window_states.append(k_window2[0, 0, :, 0].clone().numpy())
    token_labels.append([4, 5, 3])  # in the order of the slots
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

    physical_states.append(cache.k_cache[0, 0, :, 0].clone().numpy())
    window_states.append(k_window3[0, 0, :, 0].clone().numpy())
    token_labels.append([4, 5, 6])
    current_seq_lens.append(current_seq_len_3)

    axes = [plt.subplot(3, 1, i + 1) for i in range(3)]

    titles = [
        "Pass 1: Initial Fill (Tokens 1-3)",
        "Pass 2: First Rolling (Tokens 1-2 Overwritten)",
        "Pass 3: Continued Rolling (Token 3 Overwritten)",
    ]
    for i, (ax, title) in enumerate(zip(axes, titles)):
        visualize_pass(
            ax,
            title,
            physical_states[i],
            window_states[i],
            token_labels[i],
            current_seq_lens[i],
        )

    plt.suptitle("Rolling Buffer Cache Visualization", fontsize=20, y=0.98)

    explanation = (
        "The Rolling Buffer Cache maintains a fixed-size circular buffer of the most recent tokens.\n"
        "As new tokens are added, they overwrite the oldest ones in the buffer.\n"
        "When tokens are retrieved from the cache, they are returned in chronological order,\n"
        "regardless of their physical location in the buffer."
    )

    plt.tight_layout(rect=[0, 0.14, 1, 0.95], h_pad=3.0)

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

    output_file = os.path.join(output_dir, "rolling_buffer_visualization.png")
    plt.savefig(output_file, dpi=200)
    print(f"Visualization saved as '{output_file}'")
    print("\nVisualization created successfully!")


if __name__ == "__main__":
    main()
