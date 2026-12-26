import torch
from attention import GroupedQueryAttention
from mask import SlidingWindowMask
from cache import RollingBufferCache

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


def print_named_tensor(name, tensor, print_values=True):
    print(f"--- {name} ---")
    print(f"Shape: {tensor.shape}")
    print(f"Dtype: {tensor.dtype}")
    if print_values:
        print("Values:\n", tensor)
    else:
        print("(Values omitted)")
    print("-" * (len(name) + 8))


def generate_realistic_kv(batch_size, num_heads, seq_len, head_dim, offset=0):
    """Makes keys that grow with the token position, so that tokens are easy to tell apart."""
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


def test_rolling_buffer_edge_cases():
    """The window holds the last tokens in order, whatever the values are."""
    print("\n===== Rolling Buffer Edge Cases =====")

    edge_cases = ["zeros", "ones", "alternating", "extreme_values"]

    for case in edge_cases:
        print(f"\n--- Testing {case} ---")
        cache = RollingBufferCache(buffer_size=4, kv_dim=4)

        k1, v1 = get_edge_case_kv(case, 2, 2, 3, 4)
        win_k, win_v = cache.update(k1, v1, current_seq_len=3)

        assert torch.equal(win_k, k1)
        print(f"Initial window shape: {win_k.shape}")
        print(f"Initial cache shape: {cache.k_cache.shape}")

        k2, v2 = get_edge_case_kv(case, 2, 2, 2, 4)
        win_k2, win_v2 = cache.update(k2, v2, current_seq_len=5)

        print(f"Window after rolling shape: {win_k2.shape}")

        # 5 tokens went in and 4 fit, so the window is the last 4 in the order they came
        assert torch.equal(win_k2, torch.cat([k1, k2], dim=2)[:, :, -4:])
        assert torch.equal(win_v2, torch.cat([v1, v2], dim=2)[:, :, -4:])


def test_varying_sequence_lengths():
    """The cache stores padded slots as they are. Hiding them is the job of the mask."""
    print("\n===== Variable Length Sequences =====")

    cache = RollingBufferCache(buffer_size=5, kv_dim=4)
    batch_size = 3
    num_heads = 2
    head_dim = 4

    seq_lens = [2, 5, 3]
    max_len = max(seq_lens)

    k, v = generate_realistic_kv(batch_size, num_heads, max_len, head_dim)

    # zeroing the padding of the shorter sequences, so that it is easy to spot in the output
    k_masked = k.clone()
    v_masked = v.clone()
    for i, sl in enumerate(seq_lens):
        k_masked[i, :, sl:] = 0
        v_masked[i, :, sl:] = 0

    print("Input with varying sequence lengths (zeroed padding):")
    print_named_tensor("k_masked", k_masked)

    win_k, win_v = cache.update(k_masked, v_masked, current_seq_len=max_len)

    print("\nCache state after update with varying sequence lengths:")
    print_named_tensor("cache.k_cache", cache.k_cache)
    print_named_tensor("Returned window k", win_k)

    assert torch.equal(win_k, k_masked)
    assert torch.equal(win_v, v_masked)

    k2, v2 = generate_realistic_kv(batch_size, num_heads, 2, head_dim, offset=max_len)
    win_k2, win_v2 = cache.update(k2, v2, current_seq_len=max_len + 2)

    print("\nAfter second update (extending all sequences by 2):")
    print_named_tensor("Returned window k2", win_k2)

    assert torch.equal(win_k2, torch.cat([k_masked, k2], dim=2)[:, :, -5:])
    assert torch.equal(win_v2, torch.cat([v_masked, v2], dim=2)[:, :, -5:])


def test_attention_mask_edge_cases():
    """Compares each mask entry with the rule for which keys a query can see."""
    print("\n===== Mask Edge Cases =====")

    mask_generator = SlidingWindowMask(sliding_window=4).to(DEVICE)

    test_cases = [
        # (q_len, kv_len, offset, name)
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

    # passing no cache, so that the layer continues from the one it keeps itself
    chunks = [(3, 0), (1, 3), (1, 4), (2, 5)]
    inputs = []

    for seq_len, offset in chunks:
        x = torch.randn(1, seq_len, 16, device=DEVICE)
        print(f"Processing chunk: len={seq_len}, offset={offset}")

        output, (k_cache, v_cache) = gqa(x, offset=offset)

        inputs.append(x)

        print(f"Cache size after offset {offset}: {k_cache.shape}")

    # rotating all 7 keys in one go, to compare with the ones that went in chunk by chunk
    k = gqa.wk(torch.cat(inputs, dim=1)).view(1, 7, 2, 4)
    k = gqa.apply_rope(k).transpose(1, 2)  # [batch, num_kv_heads, seq_len, head_dim]

    # positions 3-6 are the last 4, and position p sits in slot p % 4
    for position in [3, 4, 5, 6]:
        assert torch.allclose(k_cache[:, :, position % 4], k[:, :, position])


def test_rolling_buffer_cache():
    """Token by token and as a prompt, the window is the last SLIDING_WINDOW tokens in order."""
    print("\n========== Test: RollingBufferCache ==========")
    kv_dim = HEAD_DIM

    print("\n--- Scenario 1: Init and single token update ---")
    cache = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    k_new, v_new = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=10
    )

    current_seq_len = 1
    print_named_tensor("Initial k_new (seq_len=1)", k_new)
    k_window, v_window = cache.update(k_new, v_new, current_seq_len)
    print_named_tensor("k_cache after 1st update", cache.k_cache)
    print_named_tensor("k_window after 1st update", k_window)
    print_named_tensor("v_window after 1st update", v_window)
    assert torch.equal(k_window, k_new)

    print("\n--- Scenario 2: Multiple single token updates (rolling) ---")
    k_new2, v_new2 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=20
    )
    current_seq_len = 2
    print_named_tensor("k_new (token 2)", k_new2)
    k_window2, v_window2 = cache.update(k_new2, v_new2, current_seq_len)
    print_named_tensor(
        f"k_cache after token 2 (cache size {SLIDING_WINDOW})", cache.k_cache
    )
    print_named_tensor("k_window after token 2", k_window2)
    assert torch.equal(k_window2, torch.cat([k_new, k_new2], dim=2))

    k_new3, v_new3 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=30
    )
    current_seq_len = 3
    print_named_tensor("k_new (token 3)", k_new3)
    k_window3, v_window3 = cache.update(k_new3, v_new3, current_seq_len)
    print_named_tensor(
        f"k_cache after token 3 (cache size {SLIDING_WINDOW})", cache.k_cache
    )
    print_named_tensor("k_window after token 3", k_window3)
    assert torch.equal(k_window3, torch.cat([k_new, k_new2, k_new3], dim=2))

    # the buffer has 3 slots, so token 4 overwrites token 1
    k_new4, v_new4 = generate_realistic_kv(
        BATCH_SIZE, NUM_KV_HEADS, seq_len=1, head_dim=kv_dim, offset=40
    )
    current_seq_len = 4
    print_named_tensor("k_new (token 4)", k_new4)
    k_window4, v_window4 = cache.update(k_new4, v_new4, current_seq_len)
    print_named_tensor(
        f"k_cache after token 4 (cache size {SLIDING_WINDOW})", cache.k_cache
    )
    print_named_tensor("k_window after token 4", k_window4)
    assert torch.equal(k_window4, torch.cat([k_new2, k_new3, k_new4], dim=2))

    print("\n--- Scenario 3: Prefill (seq_len < buffer_size) ---")
    cache_prefill_small = RollingBufferCache(buffer_size=SLIDING_WINDOW, kv_dim=kv_dim)
    prefill_len_small = SLIDING_WINDOW - 1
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
    print_named_tensor("k_cache after large prefill", cache_prefill_large.k_cache)
    print_named_tensor("k_window after large prefill", k_window_pl)
    assert torch.equal(k_window_pl, k_prefill_l[:, :, -SLIDING_WINDOW:])


def visible_keys(mask):
    """Turns the mask of the first batch item into rows of 1 (visible) and 0 (hidden)."""
    return (mask[0, 0] == 0).int().tolist()


def test_attention_mask():
    """Spells out which keys each query sees in 5 typical situations."""
    print("\n========== Test: SlidingWindowMask ==========")
    mask_generator = SlidingWindowMask(sliding_window=SLIDING_WINDOW).to(DEVICE)

    print("\n--- Scenario 1: Prefill (q_len=kv_len=SW), offset=0 ---")
    q_len1, kv_len1, offset1 = SLIDING_WINDOW, SLIDING_WINDOW, 0
    mask1 = mask_generator.get_mask(
        BATCH_SIZE, q_len1, kv_len1, offset1, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask1 (q={q_len1}, kv={kv_len1}, off={offset1})", mask1)
    assert visible_keys(mask1) == [[1, 0, 0], [1, 1, 0], [1, 1, 1]]

    print("\n--- Scenario 2: Decode (q_len=1, kv_len=SW), offset > 0 ---")
    q_len2, kv_len2, offset2 = 1, SLIDING_WINDOW, 5
    mask2 = mask_generator.get_mask(
        BATCH_SIZE, q_len2, kv_len2, offset2, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask2 (q={q_len2}, kv={kv_len2}, off={offset2})", mask2)
    assert visible_keys(mask2) == [[1, 1, 1]]

    print("\n--- Scenario 3: Short Prefill (q_len=kv_len < SW), offset=0 ---")
    q_len3, kv_len3, offset3 = SLIDING_WINDOW - 1, SLIDING_WINDOW - 1, 0
    mask3 = mask_generator.get_mask(
        BATCH_SIZE, q_len3, kv_len3, offset3, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask3 (q={q_len3}, kv={kv_len3}, off={offset3})", mask3)
    assert visible_keys(mask3) == [[1, 0], [1, 1]]

    print("\n--- Scenario 4: Chunk after cached tokens (kv_len > SW) ---")
    # the first query still needs the SW - 1 tokens before it, so there are more keys than one
    # query can see
    q_len4 = SLIDING_WINDOW
    kv_len4 = (SLIDING_WINDOW - 1) + q_len4
    offset4 = SLIDING_WINDOW * 2
    mask4 = mask_generator.get_mask(
        BATCH_SIZE, q_len4, kv_len4, offset4, device=DEVICE, dtype=DTYPE
    )
    print_named_tensor(f"Mask4 SWA (q={q_len4}, kv={kv_len4}, off={offset4})", mask4)
    assert visible_keys(mask4) == [[1, 1, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]]

    print("\n--- Scenario 5: With input_padding_mask ---")
    q_len5, kv_len5, offset5 = SLIDING_WINDOW, SLIDING_WINDOW, 0
    # hiding the first token, as if the prompt was padded on the left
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


def test_gqa_forward_integration():
    """The cache keeps its size and rolls by one slot per token, and padding gives no NaN."""
    print("\n========== Test: GroupedQueryAttention.forward (Integration) ==========")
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
    gqa.eval()

    print("\n--- Scenario 1: Prefill (seq_len = SW) ---")
    seq_len_s1 = SLIDING_WINDOW
    x_s1 = torch.randn(BATCH_SIZE, seq_len_s1, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s1 = 0
    print_named_tensor("Input x_s1", x_s1, print_values=False)

    output_s1, (k_cache_s1, v_cache_s1) = gqa.forward(x_s1, offset=offset_s1)
    print_named_tensor("Output_s1", output_s1, print_values=False)
    print_named_tensor("k_cache from first pass", k_cache_s1)

    assert k_cache_s1.shape == (
        BATCH_SIZE,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        HEAD_DIM,
    )

    print("\n--- Scenario 2: Decode (seq_len = 1, continuing from S1) ---")
    seq_len_s2 = 1
    x_s2 = torch.randn(BATCH_SIZE, seq_len_s2, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s2 = offset_s1 + seq_len_s1

    print_named_tensor("Input x_s2", x_s2, print_values=False)

    output_s2, (k_cache_s2, v_cache_s2) = gqa.forward(x_s2, offset=offset_s2)
    print_named_tensor("Output_s2", output_s2, print_values=False)
    print_named_tensor("k_cache after token 2", k_cache_s2)

    assert k_cache_s2.shape == (
        BATCH_SIZE,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        HEAD_DIM,
    )

    print("\n--- Scenario 3: Prefill then Multiple Decodes (Cache Rolling) ---")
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

    x_decode1_s3 = torch.randn(BATCH_SIZE, 1, D_MODEL, device=DEVICE, dtype=DTYPE)
    print(f"S3: Decode 1 (offset={current_offset_s3})")
    output_d1, (k_cache_d1, v_cache_d1) = gqa_s3.forward(
        x_decode1_s3, offset=current_offset_s3
    )
    print_named_tensor("S3: k_cache after decode 1", k_cache_d1)
    current_offset_s3 += 1

    x_decode2_s3 = torch.randn(BATCH_SIZE, 1, D_MODEL, device=DEVICE, dtype=DTYPE)
    print(f"S3: Decode 2 (offset={current_offset_s3})")
    output_d2, (k_cache_d2, v_cache_d2) = gqa_s3.forward(
        x_decode2_s3, offset=current_offset_s3
    )
    print_named_tensor("S3: k_cache after decode 2", k_cache_d2)
    current_offset_s3 += 1

    # the prefill fills all 3 slots, so decode 1 overwrites slot 0 and decode 2 slot 1
    assert not torch.equal(k_cache_d1[:, :, 0], k_cache_s3[:, :, 0])
    assert torch.equal(k_cache_d1[:, :, 1:], k_cache_s3[:, :, 1:])
    assert not torch.equal(k_cache_d2[:, :, 1], k_cache_d1[:, :, 1])
    assert torch.equal(k_cache_d2[:, :, [0, 2]], k_cache_d1[:, :, [0, 2]])

    print("\n--- Scenario 4: Forward with a padding mask ---")
    gqa_s4 = (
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
    gqa_s4.eval()

    seq_len_s4 = SLIDING_WINDOW
    x_s4 = torch.randn(BATCH_SIZE, seq_len_s4, D_MODEL, device=DEVICE, dtype=DTYPE)
    offset_s4 = 0

    padding_mask_s4 = torch.zeros(
        BATCH_SIZE, 1, seq_len_s4, seq_len_s4, device=DEVICE, dtype=DTYPE
    )  # [batch, 1, q_len, kv_len]
    padding_mask_s4[0, :, :, 0] = float("-inf")  # only the first batch item is padded

    print_named_tensor("Input x_s4", x_s4, print_values=False)
    print_named_tensor("padding_mask for S4", padding_mask_s4)

    output_s4, (k_cache_s4, v_cache_s4) = gqa_s4.forward(
        x_s4, offset=offset_s4, padding_mask=padding_mask_s4
    )
    print_named_tensor("Output_s4 with padding", output_s4, print_values=False)
    print_named_tensor("k_cache with padding", k_cache_s4, print_values=False)
    assert not output_s4.isnan().any()
