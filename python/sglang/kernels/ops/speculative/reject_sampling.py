import torch
import triton
import triton.language as tl


@triton.jit
def speculative_sampling_classic_kernel(
    # Pointers
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    # Strides
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    # Constants
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    cur_prob_row = 0

    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0

    # Verification Loop
    step = 1
    continue_verifying = 1

    while (step < NUM_SLOTS) and (continue_verifying == 1):
        draft_token = tl.load(cand_ptr_base + step * stride_cand_s)

        offset_prob = (
            (pid * stride_tp_b)
            + (cur_prob_row * stride_tp_s)
            + (draft_token * stride_tp_v)
        )
        offset_draft = (
            (pid * stride_dp_b)
            + (cur_prob_row * stride_dp_s)
            + (draft_token * stride_dp_v)
        )

        p = tl.load(TargetProbs + offset_prob)
        q = tl.load(DraftProbs + offset_draft)

        coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)

        if coin * q < p:
            num_accept += 1
            cur_prob_row = step
            tl.store(Predicts + last_accepted_global_idx, draft_token)

            curr_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            tl.store(
                AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                curr_global_idx,
            )
            last_accepted_global_idx = curr_global_idx

            step += 1
        else:
            continue_verifying = 0

    tl.store(AcceptTokenNum + pid, num_accept)

    # Final Sampling
    all_drafts_accepted = continue_verifying
    coin_final = tl.load(UniformSamplesFinal + pid)
    norm_sum = 0.0

    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    # DraftProbs has only num_steps rows (TargetProbs has num_steps + 1). When
    # all drafts are accepted cur_prob_row == num_steps is out of bounds for
    # DraftProbs, but the all-accepted branch samples pure target p and never
    # dereferences this pointer; on rejection cur_prob_row <= num_steps - 1.
    dp_base_ptr_safe = DraftProbs + (pid * stride_dp_b) + (cur_prob_row * stride_dp_s)

    # Pass 1: Sum
    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        v_offsets = v_start + tl.arange(0, BLOCK_V)
        mask = v_offsets < VOCAB_SIZE

        p_ptr = tp_base_ptr + v_offsets * stride_tp_v
        p_val = tl.load(p_ptr, mask=mask, other=0.0)

        if all_drafts_accepted:
            val = p_val
        else:
            q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
            q_val = tl.load(q_ptr, mask=mask, other=0.0)
            # Treat NaN q (degenerate draft rows) as 0: residual falls back to p.
            q_val = tl.where(q_val == q_val, q_val, 0.0)
            diff = p_val - q_val
            val = tl.where(diff > 0.0, diff, 0.0)

        norm_sum += tl.sum(val)

    # Pass 2: CDF. Degenerate residual (norm_sum == 0, i.e. p == q everywhere on
    # rejection) leaves the cumsum at 0 <= target_u, so final_token falls back to
    # VOCAB_SIZE - 1; acceptable since this case is numerically near-impossible.
    target_u = coin_final * norm_sum
    cum_sum = 0.0
    final_token = VOCAB_SIZE - 1
    found = 0

    for v_start in range(0, VOCAB_SIZE, BLOCK_V):
        if found == 0:
            v_offsets = v_start + tl.arange(0, BLOCK_V)
            mask = v_offsets < VOCAB_SIZE

            p_ptr = tp_base_ptr + v_offsets * stride_tp_v
            p_val = tl.load(p_ptr, mask=mask, other=0.0)

            if all_drafts_accepted:
                val = p_val
            else:
                q_ptr = dp_base_ptr_safe + v_offsets * stride_dp_v
                q_val = tl.load(q_ptr, mask=mask, other=0.0)
                # Same NaN-q guard as pass 1.
                q_val = tl.where(q_val == q_val, q_val, 0.0)
                diff = p_val - q_val
                val = tl.where(diff > 0.0, diff, 0.0)

            block_cumsum = tl.cumsum(val, axis=0)
            total_cumsum = cum_sum + block_cumsum

            candidates_mask = total_cumsum > target_u
            has_match = tl.max(candidates_mask, axis=0)

            if has_match:
                match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
                final_token = v_start + match_idx
                found = 1

            cum_sum += tl.sum(val)

    tl.store(Predicts + last_accepted_global_idx, final_token)


# The vocabulary-tiled final-token path below is adapted from sgl-project/sglang
# f78d9ce1234db4a5f7bc89f7f51125443408697a (blob
# 993f82570705a2250f265cd9d4acec9fc9308915), introduced by Rohith Rachala in
# 93dbe651f0b96c9a957aeb286652ee907e05fcff (#48949). Only the classic,
# non-block-verification portion is used here.
@triton.jit
def _split_chain_walk(
    Predicts,
    AcceptIndex,
    Candidates,
    RetriveIndex,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    pid,
    do_store,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
):
    """Run the classic chain walk, storing only in the tile-zero program."""
    cur_prob_row = 0
    cand_ptr_base = Candidates + pid * stride_cand_b
    idx_ptr_base = RetriveIndex + pid * stride_idx_b
    uni_ptr_base = UniformSamples + pid * stride_uni_b

    root_global_idx = tl.load(idx_ptr_base + 0 * stride_idx_s)
    if do_store:
        tl.store(AcceptIndex + pid * stride_idx_b + 0 * stride_idx_s, root_global_idx)
    last_accepted_global_idx = root_global_idx

    num_accept = 0
    step = 1
    continue_verifying = 1
    while (step < NUM_SLOTS) and (continue_verifying == 1):
        draft_token = tl.load(cand_ptr_base + step * stride_cand_s)
        p = tl.load(
            TargetProbs
            + pid * stride_tp_b
            + cur_prob_row * stride_tp_s
            + draft_token * stride_tp_v
        )
        q = tl.load(
            DraftProbs
            + pid * stride_dp_b
            + cur_prob_row * stride_dp_s
            + draft_token * stride_dp_v
        )
        coin = tl.load(uni_ptr_base + (step - 1) * stride_uni_s)
        # Keep Penny's classic comparison exactly: upstream additionally
        # rejects q outside [0, 1], which is not part of this kernel.
        if coin * q < p:
            num_accept += 1
            cur_prob_row = step
            if do_store:
                tl.store(Predicts + last_accepted_global_idx, draft_token)
            last_accepted_global_idx = tl.load(idx_ptr_base + step * stride_idx_s)
            if do_store:
                tl.store(
                    AcceptIndex + pid * stride_idx_b + num_accept * stride_idx_s,
                    last_accepted_global_idx,
                )
            step += 1
        else:
            continue_verifying = 0
    return num_accept, cur_prob_row, last_accepted_global_idx


@triton.jit
def _split_residual_tile(
    TargetProbs,
    DraftProbs,
    pid,
    cur_prob_row,
    all_drafts_accepted,
    v_start,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One tile with the classic kernel's residual arithmetic."""
    tp_base_ptr = TargetProbs + (pid * stride_tp_b) + (cur_prob_row * stride_tp_s)
    dp_base_ptr_safe = DraftProbs + (pid * stride_dp_b) + (cur_prob_row * stride_dp_s)
    v_offsets = v_start + tl.arange(0, BLOCK_V)
    mask = v_offsets < VOCAB_SIZE
    p_val = tl.load(tp_base_ptr + v_offsets * stride_tp_v, mask=mask, other=0.0)
    if all_drafts_accepted:
        val = p_val
    else:
        q_val = tl.load(
            dp_base_ptr_safe + v_offsets * stride_dp_v, mask=mask, other=0.0
        )
        # Match Penny's NaN-only guard; do not add upstream's range check.
        q_val = tl.where(q_val == q_val, q_val, 0.0)
        diff = p_val - q_val
        val = tl.where(diff > 0.0, diff, 0.0)
    return val


@triton.jit
def _split_sum_kernel(
    Predicts,
    AcceptIndex,
    AcceptTokenNum,
    Candidates,
    RetriveIndex,
    UniformSamples,
    TargetProbs,
    DraftProbs,
    TileSums,
    Result,
    Arrived,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    """Reduce one residual tile and perform the classic walk's stores in tile 0."""
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    num_accept, cur_prob_row, _ = _split_chain_walk(
        Predicts,
        AcceptIndex,
        Candidates,
        RetriveIndex,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        pid,
        tile == 0,
        stride_cand_b,
        stride_cand_s,
        stride_idx_b,
        stride_idx_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
    )
    if tile == 0:
        tl.store(AcceptTokenNum + pid, num_accept)
        # The stock fallback when no tile matches (degenerate residual).
        tl.store(Result + pid, VOCAB_SIZE - 1)
        # Scratch is empty on allocation. Initialize it on-device on every
        # invocation so a cold CUDA graph capture records a complete split.
        tl.store(Arrived + pid, 0)
    all_drafts_accepted = num_accept == NUM_SLOTS - 1
    val = _split_residual_tile(
        TargetProbs,
        DraftProbs,
        pid,
        cur_prob_row,
        all_drafts_accepted,
        tile * BLOCK_V,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
    )
    tl.store(TileSums + pid * NUM_TILES + tile, tl.sum(val))


@triton.jit
def _split_cdf_kernel(
    Predicts,
    Candidates,
    RetriveIndex,
    UniformSamples,
    UniformSamplesFinal,
    TargetProbs,
    DraftProbs,
    TileSums,
    Result,
    Arrived,
    stride_cand_b,
    stride_cand_s,
    stride_idx_b,
    stride_idx_s,
    stride_uni_b,
    stride_uni_s,
    stride_tp_b,
    stride_tp_s,
    stride_tp_v,
    stride_dp_b,
    stride_dp_s,
    stride_dp_v,
    NUM_SLOTS: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    BLOCK_V: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    """Apply the classic ordered CDF tiles and synchronize the last arrival."""
    pid = tl.program_id(0)
    tile = tl.program_id(1)
    num_accept, cur_prob_row, last_idx = _split_chain_walk(
        Predicts,
        Predicts,  # AcceptIndex is unused here: do_store is False
        Candidates,
        RetriveIndex,
        UniformSamples,
        TargetProbs,
        DraftProbs,
        pid,
        False,
        stride_cand_b,
        stride_cand_s,
        stride_idx_b,
        stride_idx_s,
        stride_uni_b,
        stride_uni_s,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        NUM_SLOTS,
    )
    all_drafts_accepted = num_accept == NUM_SLOTS - 1

    # Accumulate tile sums in tile order from 0.0, as the classic pass 1 does.
    norm_sum = 0.0
    cum_sum = 0.0
    for t in tl.static_range(NUM_TILES):
        if t == tile:
            cum_sum = norm_sum
        norm_sum += tl.load(TileSums + pid * NUM_TILES + t)

    target_u = tl.load(UniformSamplesFinal + pid) * norm_sum
    v_start = tile * BLOCK_V
    val = _split_residual_tile(
        TargetProbs,
        DraftProbs,
        pid,
        cur_prob_row,
        all_drafts_accepted,
        v_start,
        stride_tp_b,
        stride_tp_s,
        stride_tp_v,
        stride_dp_b,
        stride_dp_s,
        stride_dp_v,
        VOCAB_SIZE,
        BLOCK_V,
    )
    total_cumsum = cum_sum + tl.cumsum(val, axis=0)
    candidates_mask = total_cumsum > target_u
    if tl.max(candidates_mask, axis=0):
        match_idx = tl.argmax(candidates_mask.to(tl.int32), axis=0)
        # The first matching tile/index in the classic loop is the minimum id.
        tl.atomic_min(Result + pid, v_start + match_idx, sem="relaxed", scope="gpu")

    # Each program's atomic minimum is ordered before its arrival. The last
    # arrival acquires the RMW chain and then publishes the classic final store.
    tl.debug_barrier()
    arrived = tl.atomic_add(Arrived + pid, 1, sem="acq_rel", scope="gpu")
    if arrived == NUM_TILES - 1:
        final_token = tl.atomic_add(Result + pid, 0, sem="relaxed", scope="gpu")
        tl.store(Predicts + last_idx, final_token)
        tl.atomic_xchg(Arrived + pid, 0, sem="relaxed", scope="gpu")


def _chain_speculative_sampling_split(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    *,
    batch_size,
    num_slots,
    vocab_size,
    num_tiles,
    block_v,
    num_warps,
):
    """Launch the classic split with scratch owned by this invocation only."""
    device = target_probs.device
    tile_sums = torch.empty((batch_size, num_tiles), dtype=torch.float32, device=device)
    result = torch.empty((batch_size,), dtype=torch.int32, device=device)
    arrived = torch.empty((batch_size,), dtype=torch.int32, device=device)
    strides = (
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
    )
    consts = dict(
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        NUM_TILES=num_tiles,
    )
    grid = (batch_size, num_tiles)
    _split_sum_kernel[grid](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        target_probs,
        draft_probs,
        tile_sums,
        result,
        arrived,
        *strides,
        **consts,
        num_warps=num_warps,
    )
    _split_cdf_kernel[grid](
        predicts,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        tile_sums,
        result,
        arrived,
        *strides,
        **consts,
        num_warps=num_warps,
    )
    return True


def chain_speculative_sampling_triton(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,  # not used in chain verification
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    threshold_single,
    threshold_acc,
    deterministic,  # not used
    *,
    split: bool = False,
):
    batch_size, num_slots = candidates.shape
    vocab_size = target_probs.shape[-1]

    if split and target_probs.dtype == draft_probs.dtype == torch.float32:
        _chain_speculative_sampling_split(
            predicts,
            accept_index,
            accept_token_num,
            candidates,
            retrive_index,
            uniform_samples,
            uniform_samples_for_final_sampling,
            target_probs,
            draft_probs,
            batch_size=batch_size,
            num_slots=num_slots,
            vocab_size=vocab_size,
            num_tiles=triton.cdiv(vocab_size, 4096),
            block_v=4096,
            num_warps=4,
        )
        return

    grid = (batch_size,)
    speculative_sampling_classic_kernel[grid](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        candidates.stride(0),
        candidates.stride(1),
        retrive_index.stride(0),
        retrive_index.stride(1),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        target_probs.stride(0),
        target_probs.stride(1),
        target_probs.stride(2),
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_probs.stride(2),
        NUM_SLOTS=num_slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=4096,
    )
