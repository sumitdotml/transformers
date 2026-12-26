import sys
import os
import torch
import torch.nn as nn
from typing import Tuple, Optional, List

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)


from attention import GroupedQueryAttention
from rope import RoPE
from mask import SlidingWindowMask
from cache import RollingBufferCache

# --- Test Configuration ---
D_MODEL = 16
HEAD_DIM = 4
NUM_Q_HEADS = 4
NUM_KV_HEADS = 2
SLIDING_WINDOW = 3
MAX_POS_EMBEDDINGS = 10
ROPE_BASE = 10000.0
BATCH_SIZE = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

# --- Enhanced Test Parameters ---
TEST_CASES = [
    (3, 1, torch.float32),
    (4, 2, torch.float16),
    (5, 3, torch.bfloat16),
    (1024, 8, torch.float32),
]


def print_named_tensor(name, tensor, print_values=True):
    print(f"--- {name} ---")
    print(f"Shape: {tensor.shape}")
    print(f"Dtype: {tensor.dtype}")
    if print_values:
        print("Values:\n", tensor)
    else:
        print("(Values omitted)")
    print("-" * (len(name) + 8))


# --- Data Generators ---
def generate_realistic_kv(batch_size, num_heads, seq_len, head_dim, offset=0):
    device = DEVICE
    positions = torch.arange(offset, offset + seq_len, device=device)
    pos_scale = torch.arange(1, head_dim + 1, device=device).view(1, 1, 1, -1)

    base = positions.view(1, 1, -1, 1) * pos_scale * 0.1
    head_mod = torch.arange(num_heads, device=device).view(1, -1, 1, 1) * 0.5
    batch_offsets = torch.arange(batch_size, device=device).view(-1, 1, 1, 1) * 0.3

    keys = (base + head_mod + batch_offsets).to(DTYPE)
    values = keys * 0.5 - torch.sin(positions * 0.1).view(1, 1, -1, 1)
    return keys.expand(batch_size, num_heads, seq_len, head_dim), values


def get_edge_case_kv(case_type, batch_size, num_heads, seq_len, head_dim):
    device, dtype = DEVICE, DTYPE
    if case_type == "zeros":
        k = torch.zeros(
            (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
        )
        v = torch.zeros(
            (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
        )
        return k, v
    elif case_type == "ones":
        k = torch.ones(
            (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
        )
        v = (
            torch.ones(
                (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
            )
            * 0.5
        )
        return k, v
    elif case_type == "alternating":
        k_tensor = torch.empty(
            (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
        )
        v_tensor = torch.empty(
            (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
        )
        for b in range(batch_size):
            for h in range(num_heads):
                for s in range(seq_len):
                    k_tensor[b, h, s] = torch.tensor(
                        [1 if (i + s) % 2 == 0 else -1 for i in range(head_dim)]
                    )
                    # Make v different than k
                    v_tensor[b, h, s] = torch.tensor(
                        [1 if (i + s) % 2 == 1 else -1 for i in range(head_dim)]
                    )
        return k_tensor, v_tensor
    elif case_type == "extreme_values":
        k = (
            torch.rand(
                (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
            )
            * 1e3
            - 5e2
        )
        v = (
            torch.rand(
                (batch_size, num_heads, seq_len, head_dim), device=device, dtype=dtype
            )
            * 1e2
            + 1e1
        )
        return k, v
    else:
        raise ValueError(f"Unknown edge case: {case_type}")


# --- Enhanced Test Cases ---
def test_rolling_buffer_edge_cases():
    """Tests cache behavior with challenging input patterns"""
    print("\n===== Enhanced Rolling Buffer Edge Cases =====")

    edge_cases = ["zeros", "ones", "alternating", "extreme_values"]

    for case in edge_cases:
        print(f"\n--- Testing {case} ---")
        cache = RollingBufferCache(buffer_size=4, kv_dim=4)

        # Initial fill
        k1, v1 = get_edge_case_kv(case, 2, 2, 3, 4)
        win_k, win_v = cache.update(k1, v1, current_seq_len=3)

        # Verify initial window shape and content
        assert win_k.shape == (
            2,
            2,
            3,
            4,
        ), f"Expected initial window shape (2,2,3,4), got {win_k.shape}"
        assert torch.allclose(win_k, k1), f"Initial window should match input exactly"

        # Print for debugging
        print(f"Initial window shape: {win_k.shape}")
        print(f"Initial cache shape: {cache.k_cache.shape}")

        # Add more tokens (which causes rolling)
        k2, v2 = get_edge_case_kv(case, 2, 2, 2, 4)
        win_k2, win_v2 = cache.update(k2, v2, current_seq_len=5)

        # Verify window shape after rolling
        print(f"Window after rolling shape: {win_k2.shape}")
        assert win_k2.shape == (
            2,
            2,
            4,
            4,
        ), f"Expected shape (2,2,4,4), got {win_k2.shape}"

        # 5 tokens went in and 4 fit, so the window is the last 4 in the order they came
        assert torch.equal(win_k2, torch.cat([k1, k2], dim=2)[:, :, -4:])
        assert torch.equal(win_v2, torch.cat([v1, v2], dim=2)[:, :, -4:])
        print(f"Passed {case} case")


def test_varying_sequence_lengths():
    """The cache stores padded slots as they are. Hiding them is the job of the mask."""
    print("\n===== Variable Length Sequences =====")

    cache = RollingBufferCache(buffer_size=5, kv_dim=4)
    batch_size = 3
    num_heads = 2
    head_dim = 4

    # Batch items have different sequence lengths
    seq_lens = [2, 5, 3]
    max_len = max(seq_lens)

    # Generate inputs
    k, v = generate_realistic_kv(batch_size, num_heads, max_len, head_dim)

    # Mask out padding for shorter sequences (for visual inspection)
    k_masked = k.clone()
    v_masked = v.clone()
    for i, sl in enumerate(seq_lens):
        if sl < max_len:
            k_masked[i, :, sl:] = 0  # Zero out positions beyond sequence length
            v_masked[i, :, sl:] = 0

    # Print the input to show varying sequence lengths
    print("Input with varying sequence lengths (zeroed padding):")
    print_named_tensor("k_masked", k_masked)

    # Update cache with sequence length info
    win_k, win_v = cache.update(k_masked, v_masked, current_seq_len=max_len)

    # Print result
    print("\nCache state after update with varying sequence lengths:")
    print_named_tensor("cache.k_cache", cache.k_cache)
    print_named_tensor("Returned window k", win_k)

    assert torch.equal(win_k, k_masked)
    assert torch.equal(win_v, v_masked)

    # Now test a second update to see how rolling works with varying seqlens
    k2, v2 = generate_realistic_kv(batch_size, num_heads, 2, head_dim, offset=max_len)
    win_k2, win_v2 = cache.update(k2, v2, current_seq_len=max_len + 2)

    print("\nAfter second update (extending all sequences by 2):")
    print_named_tensor("Returned window k2", win_k2)

    assert torch.equal(win_k2, torch.cat([k_masked, k2], dim=2)[:, :, -5:])
    assert torch.equal(win_v2, torch.cat([v_masked, v2], dim=2)[:, :, -5:])


def test_attention_mask_edge_cases():
    """Tests mask generation for challenging positions"""
    print("\n===== Mask Edge Cases =====")

    mask_generator = SlidingWindowMask(sliding_window=4).to(DEVICE)

    test_cases = [
        # (q_len, kv_len, offset, expected_mask_pattern)
        (4, 4, 0, "lower_triangular"),
        (1, 4, 5, "full_window"),
        (3, 3, 2, "partial_window"),
        (4, 4, 10, "sliding_window"),
        (2, 5, 3, "mixed_lengths"),
    ]

    for q_len, kv_len, offset, case_type in test_cases:
        mask = mask_generator.get_mask(2, q_len, kv_len, offset)
        print(
            f"\nTesting mask: {case_type} (q_len={q_len}, kv_len={kv_len}, offset={offset})"
        )
        print_named_tensor(f"Mask for {case_type}", mask)

        # a query sees a key if the key is not later and is less than 4 positions back
        for i in range(q_len):
            for j in range(kv_len):
                q_position = offset + i
                k_position = offset + q_len - kv_len + j
                visible = 0 <= q_position - k_position < 4
                expected = 0.0 if visible else float("-inf")
                assert (mask[:, 0, i, j] == expected).all()

        print(f"Passed {case_type} case")


def test_rope_interaction():
    """Each slot of the cache holds the key of the right token, rotated by its position."""
    print("\n===== RoPE Position Validation =====")
    gqa = GroupedQueryAttention(
        d_model=16,
        num_heads=4,
        num_kv_heads=2,
        rope_base=10000,
        sliding_window=4,
        max_position_embeddings=1024,
    ).to(DEVICE)

    # We'll use the GQA's own cache rather than passing an external one
    # This ensures the cache is properly initialized
    chunks = [(3, 0), (1, 3), (1, 4), (2, 5)]
    inputs = []

    # Process each chunk
    for seq_len, offset in chunks:
        x = torch.randn(1, seq_len, 16, device=DEVICE)
        print(f"Processing chunk: len={seq_len}, offset={offset}")

        # Call without passing past_key_value - GQA will use its internal cache
        output, (k_cache, v_cache) = gqa(x, offset=offset)

        inputs.append(x)

        # Print cache shape for debugging
        print(f"Cache size after offset {offset}: {k_cache.shape}")

    # rotating all 7 keys in one go, to compare with the ones that went in chunk by chunk
    k = gqa.wk(torch.cat(inputs, dim=1)).view(1, 7, 2, 4)
    k = gqa.apply_rope(k).transpose(1, 2)  # [batch, num_kv_heads, seq_len, head_dim]

    # positions 3-6 are the last 4, and position p sits in slot p % 4
    for position in [3, 4, 5, 6]:
        assert torch.allclose(k_cache[:, :, position % 4], k[:, :, position])

    print("RoPE position test passed: Sliding window maintained correct positions")


# --- Core Test Suite ---
def test_rolling_buffer_cache():
    print("\n========== Test: RollingBufferCache ==========")
    kv_dim = HEAD_DIM  # In RollingBufferCache, kv_dim is head_dim for K/V heads

    # Scenario 1: Initialization and single token update
    print("\n--- Scenario 1: Init and single token update ---")
    cache = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    k_new, v_new = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=10
    )

    current_seq_len = 1  # First token
    print_named_tensor("Initial k_new (seq_len=1)", k_new)
    k_window, v_window = cache.update(k_new, v_new, current_seq_len)
    print_named_tensor("k_cache after 1st update", cache.k_cache)
    print_named_tensor("k_window after 1st update", k_window)
    print_named_tensor("v_window after 1st update", v_window)
    assert torch.equal(k_window, k_new)

    # Scenario 2: More single token updates to show rolling
    print("\n--- Scenario 2: Multiple single token updates (rolling) ---")
    # Token 2
    k_new2, v_new2 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=20
    )
    current_seq_len = 2
    print_named_tensor("k_new (token 2)", k_new2)
    k_window2, v_window2 = cache.update(k_new2, v_new2, current_seq_len)
    print_named_tensor(
        f"k_cache after token 2 (cache size {SLIDING_WINDOW})", cache.k_cache
    )
    print_named_tensor("k_window after token 2", k_window2)  # Should contain token 1, 2
    assert torch.equal(k_window2, torch.cat([k_new, k_new2], dim=2))

    # Token 3
    k_new3, v_new3 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=30
    )
    current_seq_len = 3
    print_named_tensor("k_new (token 3)", k_new3)
    k_window3, v_window3 = cache.update(k_new3, v_new3, current_seq_len)
    print_named_tensor(
        f"k_cache after token 3 (cache size {SLIDING_WINDOW})", cache.k_cache
    )
    print_named_tensor(
        "k_window after token 3", k_window3
    )  # Should contain token 1, 2, 3 (if SLIDING_WINDOW >=3)
    assert torch.equal(k_window3, torch.cat([k_new, k_new2, k_new3], dim=2))

    # Token 4 (causes rolling if SLIDING_WINDOW = 3)
    k_new4, v_new4 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=40
    )
    current_seq_len = 4
    print_named_tensor("k_new (token 4)", k_new4)
    k_window4, v_window4 = cache.update(k_new4, v_new4, current_seq_len)
    print_named_tensor(
        f"k_cache after token 4 (cache size {SLIDING_WINDOW})",
        cache.k_cache,
        print_values=True,
    )
    print_named_tensor(
        "k_window after token 4", k_window4
    )  # If SW=3, should contain tokens 2,3,4
    assert torch.equal(k_window4, torch.cat([k_new2, k_new3, k_new4], dim=2))

    # Scenario 3: Prefill with seq_len < buffer_size
    print("\n--- Scenario 3: Prefill (seq_len < buffer_size) ---")
    cache_prefill_small = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    prefill_len_small = SLIDING_WINDOW - 1
    if prefill_len_small <= 0:
        prefill_len_small = 1  # ensure positive
    k_prefill_s, v_prefill_s = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, prefill_len_small, kv_dim, offset=50
    )
    current_seq_len_s = prefill_len_small
    print_named_tensor(f"k_prefill_s (seq_len={prefill_len_small})", k_prefill_s)
    k_window_ps, _ = cache_prefill_small.update(
        k_prefill_s, v_prefill_s, current_seq_len_s
    )
    print_named_tensor("k_cache after small prefill", cache_prefill_small.k_cache)
    print_named_tensor("k_window after small prefill", k_window_ps)
    assert torch.equal(k_window_ps, k_prefill_s)

    # Scenario 4: Prefill with seq_len == buffer_size
    print("\n--- Scenario 4: Prefill (seq_len == buffer_size) ---")
    cache_prefill_eq = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    prefill_len_eq = SLIDING_WINDOW
    k_prefill_eq, v_prefill_eq = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, prefill_len_eq, kv_dim, offset=60
    )
    current_seq_len_eq = prefill_len_eq
    print_named_tensor(f"k_prefill_eq (seq_len={prefill_len_eq})", k_prefill_eq)
    k_window_peq, _ = cache_prefill_eq.update(
        k_prefill_eq, v_prefill_eq, current_seq_len_eq
    )
    print_named_tensor("k_cache after eq prefill", cache_prefill_eq.k_cache)
    print_named_tensor("k_window after eq prefill", k_window_peq)
    assert torch.equal(k_window_peq, k_prefill_eq)

    # Scenario 5: Prefill with seq_len > buffer_size
    print("\n--- Scenario 5: Prefill (seq_len > buffer_size) ---")
    cache_prefill_large = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    prefill_len_large = SLIDING_WINDOW + 2
    k_prefill_l, v_prefill_l = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, prefill_len_large, kv_dim, offset=70
    )
    current_seq_len_l = prefill_len_large
    print_named_tensor(f"k_prefill_l (seq_len={prefill_len_large})", k_prefill_l)
    k_window_pl, _ = cache_prefill_large.update(
        k_prefill_l, v_prefill_l, current_seq_len_l
    )
    print_named_tensor(
        "k_cache after large prefill", cache_prefill_large.k_cache
    )  # Should contain last SLIDING_WINDOW tokens
    print_named_tensor(
        "k_window after large prefill", k_window_pl
    )  # Window should be SLIDING_WINDOW
    assert torch.equal(k_window_pl, k_prefill_l[:, :, -SLIDING_WINDOW:])

    print("========== End Test: RollingBufferCache ==========")


def visible_keys(mask):
    """Turns the mask of the first batch item into rows of 1 (visible) and 0 (hidden)."""
    return (mask[0, 0] == 0).int().tolist()


def test_attention_mask():
    print("\n========== Test: SlidingWindowMask ==========")
    # Create a SlidingWindowMask instance
    mask_generator = SlidingWindowMask(sliding_window=SLIDING_WINDOW).to(DEVICE)

    # Scenario 1: Prefill, q_len == kv_len == SLIDING_WINDOW, offset = 0
    print("\n--- Scenario 1: Prefill (q_len=kv_len=SW), offset=0 ---")
    q_len1, kv_len1, offset1 = SLIDING_WINDOW, SLIDING_WINDOW, 0
    mask1 = mask_generator.get_mask(
        BATCH_SIZE, q_len1, kv_len1, offset1, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask1 (q={q_len1}, kv={kv_len1}, off={offset1})", mask1)
    assert visible_keys(mask1) == [[1, 0, 0], [1, 1, 0], [1, 1, 1]]

    # Scenario 2: Decode, q_len = 1, kv_len == SLIDING_WINDOW, offset > 0
    print("\n--- Scenario 2: Decode (q_len=1, kv_len=SW), offset > 0 ---")
    q_len2, kv_len2, offset2 = 1, SLIDING_WINDOW, 5
    mask2 = mask_generator.get_mask(
        BATCH_SIZE, q_len2, kv_len2, offset2, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask2 (q={q_len2}, kv={kv_len2}, off={offset2})", mask2)
    assert visible_keys(mask2) == [[1, 1, 1]]

    # Scenario 3: Prefill, q_len < SLIDING_WINDOW, kv_len == q_len, offset = 0
    print("\n--- Scenario 3: Short Prefill (q_len=kv_len < SW), offset=0 ---")
    q_len3_val = max(1, SLIDING_WINDOW - 1)
    q_len3, kv_len3, offset3 = q_len3_val, q_len3_val, 0
    mask3 = mask_generator.get_mask(
        BATCH_SIZE, q_len3, kv_len3, offset3, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask3 (q={q_len3}, kv={kv_len3}, off={offset3})", mask3)
    assert visible_keys(mask3) == [[1, 0], [1, 1]]

    # Scenario 4: a chunk after cached tokens. The first query still needs the SW - 1 tokens
    # before it, so there are more keys than one query may see
    print("\n--- Scenario 4: Chunk after cached tokens (kv_len > SW) ---")
    q_len4 = SLIDING_WINDOW
    kv_len4 = (SLIDING_WINDOW - 1) + q_len4
    offset4 = SLIDING_WINDOW * 2
    mask4 = mask_generator.get_mask(
        BATCH_SIZE, q_len4, kv_len4, offset4, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask4 SWA (q={q_len4}, kv={kv_len4}, off={offset4})", mask4)
    assert visible_keys(mask4) == [[1, 1, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]]

    # Scenario 5: With input_padding_mask
    print("\n--- Scenario 5: With input_padding_mask ---")
    q_len5, kv_len5, offset5 = SLIDING_WINDOW, SLIDING_WINDOW, 0
    # Create a padding mask (-inf for pad, 0 for attend) that hides the first key token
    padding_mask_val = torch.zeros(
        BATCH_SIZE, 1, q_len5, kv_len5, device=DEVICE, dtype=DTYPE
    )
    padding_mask_val[:, :, :, 0] = float("-inf")
    print_named_tensor("Custom padding_mask_val", padding_mask_val)
    mask5 = mask_generator.get_mask(
        BATCH_SIZE,
        q_len5,
        kv_len5,
        offset5,
        input_padding_mask=padding_mask_val,
        device=DEVICE,
        dtype=DTYPE,
    )
    print_named_tensor(
        f"Mask5 with padding (q={q_len5}, kv={kv_len5}, off={offset5})", mask5
    )
    # the padding token still sees itself, but no later token sees it
    assert visible_keys(mask5) == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]

    print("========== End Test: SlidingWindowMask ==========")


def test_gqa_forward_integration():
    print("\n========== Test: GroupedQueryAttention.forward (Integration) ==========")
    # Create a fresh GQA instance for testing
    gqa = (
        GroupedQueryAttention(
            d_model=D_MODEL,
            num_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            rope_base=ROPE_BASE,
            sliding_window=SLIDING_WINDOW,
            max_position_embeddings=MAX_POS_EMBEDDINGS,
        )
        .to(DEVICE)
        .to(DTYPE)
    )
    gqa.eval()  # Set to eval mode

    # Scenario 1: Prefill (seq_len = SLIDING_WINDOW)
    print("\n--- Scenario 1: Prefill (seq_len = SW) ---")
    seq_len_s1 = SLIDING_WINDOW
    x_s1 = torch.randn(BATCH_SIZE, seq_len_s1, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s1 = 0
    print_named_tensor("Input x_s1", x_s1, print_values=False)

    # Do initial forward pass
    output_s1, (k_cache_s1, v_cache_s1) = gqa.forward(x_s1, offset=offset_s1)
    print_named_tensor("Output_s1", output_s1, print_values=False)
    print_named_tensor("k_cache from first pass", k_cache_s1, print_values=True)

    # Verify cache shape
    assert k_cache_s1.shape == (
        BATCH_SIZE,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        HEAD_DIM,
    ), f"Expected cache shape {(BATCH_SIZE, NUM_KV_HEADS, SLIDING_WINDOW, HEAD_DIM)}, got {k_cache_s1.shape}"

    # Scenario 2: Decode (seq_len = 1), continuing from S1
    print("\n--- Scenario 2: Decode (seq_len = 1, continuing from S1) ---")
    seq_len_s2 = 1
    x_s2 = torch.randn(BATCH_SIZE, seq_len_s2, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s2 = offset_s1 + seq_len_s1  # Offset is previous total length

    print_named_tensor("Input x_s2", x_s2, print_values=False)

    # Pass sequence 2
    output_s2, (k_cache_s2, v_cache_s2) = gqa.forward(x_s2, offset=offset_s2)
    print_named_tensor("Output_s2", output_s2, print_values=False)
    print_named_tensor("k_cache after token 2", k_cache_s2, print_values=True)

    # Still should have same shape
    assert k_cache_s2.shape == (
        BATCH_SIZE,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        HEAD_DIM,
    ), f"Expected cache shape {(BATCH_SIZE, NUM_KV_HEADS, SLIDING_WINDOW, HEAD_DIM)}, got {k_cache_s2.shape}"

    # Scenario 3: Prefill then multiple Decodes with new instance
    print("\n--- Scenario 3: Prefill then Multiple Decodes (Cache Rolling) ---")
    # Create new instance for this test
    gqa_s3 = (
        GroupedQueryAttention(
            d_model=D_MODEL,
            num_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            rope_base=ROPE_BASE,
            sliding_window=SLIDING_WINDOW,
            max_position_embeddings=MAX_POS_EMBEDDINGS,
        )
        .to(DEVICE)
        .to(DTYPE)
    )
    gqa_s3.eval()

    # Prefill
    prefill_len_s3 = SLIDING_WINDOW
    x_prefill_s3 = torch.randn(
        BATCH_SIZE, prefill_len_s3, D_MODEL, device=DEVICE, dtype=DTYPE
    )
    current_offset_s3 = 0
    print(f"S3: Prefill (len={prefill_len_s3}, offset={current_offset_s3})")
    output_s3, (k_cache_s3, v_cache_s3) = gqa_s3.forward(
        x_prefill_s3, offset=current_offset_s3
    )
    print_named_tensor("S3: k_cache after prefill", k_cache_s3)
    current_offset_s3 += prefill_len_s3

    # Decode 1
    x_decode1_s3 = torch.randn(BATCH_SIZE, 1, D_MODEL, device=DEVICE, dtype=DTYPE)
    print(f"S3: Decode 1 (offset={current_offset_s3})")
    output_d1, (k_cache_d1, v_cache_d1) = gqa_s3.forward(
        x_decode1_s3, offset=current_offset_s3
    )
    print_named_tensor("S3: k_cache after decode 1", k_cache_d1)
    current_offset_s3 += 1

    # Decode 2
    x_decode2_s3 = torch.randn(BATCH_SIZE, 1, D_MODEL, device=DEVICE, dtype=DTYPE)
    print(f"S3: Decode 2 (offset={current_offset_s3})")
    output_d2, (k_cache_d2, v_cache_d2) = gqa_s3.forward(
        x_decode2_s3, offset=current_offset_s3
    )
    print_named_tensor("S3: k_cache after decode 2", k_cache_d2)
    current_offset_s3 += 1

    # If SLIDING_WINDOW=3, prefill fills it. Decode1 causes first prefill token to roll out. Decode2 causes second.
    # Verify shapes remain consistent
    assert k_cache_d2.shape == (
        BATCH_SIZE,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        HEAD_DIM,
    ), f"Expected cache shape {(BATCH_SIZE, NUM_KV_HEADS, SLIDING_WINDOW, HEAD_DIM)}, got {k_cache_d2.shape}"

    # Scenario 4: Forward pass with attention_mask (padding)
    print("\n--- Scenario 4: Forward with padding attention_mask ---")
    gqa_s4 = (
        GroupedQueryAttention(  # Fresh GQA instance
            d_model=D_MODEL,
            num_heads=NUM_Q_HEADS,
            num_kv_heads=NUM_KV_HEADS,
            rope_base=ROPE_BASE,
            sliding_window=SLIDING_WINDOW,
            max_position_embeddings=MAX_POS_EMBEDDINGS,
        )
        .to(DEVICE)
        .to(DTYPE)
    )
    gqa_s4.eval()

    seq_len_s4 = SLIDING_WINDOW
    x_s4 = torch.randn(BATCH_SIZE, seq_len_s4, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s4 = 0

    # Create a padding mask: B, 1, Q, K
    attn_mask_s4 = torch.zeros(
        BATCH_SIZE, 1, seq_len_s4, seq_len_s4, device=DEVICE, dtype=DTYPE
    )
    if BATCH_SIZE > 0:
        attn_mask_s4[0, :, :, -1] = float(
            "-inf"
        )  # First batch item cannot attend to the last key/token

    print_named_tensor("Input x_s4", x_s4, print_values=False)
    print_named_tensor("attention_mask for S4", attn_mask_s4)

    output_s4, (k_cache_s4, v_cache_s4) = gqa_s4.forward(
        x_s4, offset=offset_s4, padding_mask=attn_mask_s4
    )
    print_named_tensor("Output_s4 with padding", output_s4, print_values=False)
    print_named_tensor("k_cache with padding", k_cache_s4, print_values=False)
    assert not output_s4.isnan().any()

    print("========== End Test: GroupedQueryAttention.forward (Integration) ==========")


if __name__ == "__main__":
    # Handle RoPE dependency
    if not os.path.exists(os.path.join(parent_dir, "rope.py")):
        with open(os.path.join(parent_dir, "rope.py"), "w") as f:
            f.write(
                """import torch.nn as nn\nclass RoPE(nn.Module):
            def __init__(self, dim, max_seq_len, base): super().__init__()
            def forward(self, x, offset=0): return x"""
            )

    # Execute all tests
    test_rolling_buffer_edge_cases()
    test_varying_sequence_lengths()
    test_attention_mask_edge_cases()
    test_rope_interaction()
    test_rolling_buffer_cache()
    test_attention_mask()
    test_gqa_forward_integration()

    print("\nAll tests completed. Review outputs for verification.")
