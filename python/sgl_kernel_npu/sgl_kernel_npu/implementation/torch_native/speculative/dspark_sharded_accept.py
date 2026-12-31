"""Torch reference implementation of DSpark sharded rejection sampling."""

from typing import Callable, Optional

import torch
from sgl_kernel_npu.implementation.torch_native.sample.markov_sample import _philox

_ACCEPT_STEP = 0xFFFFFFFE
_BONUS_STEP = 0xFFFFFFFF
_UNIFORM_SCALE = 2.3283064365386963e-10
_UINT_TO_UNIFORM_SCALE = 4.6566127342e-10


def _uint32_to_uniform_float_torch(words: torch.Tensor) -> torch.Tensor:
    """Match Triton's uint_to_uniform_float(uint32) in [0, 1)."""
    signed = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int64)
    mag = torch.where(signed < 0, -signed - 1, signed)
    return mag.to(torch.float32) * _UINT_TO_UNIFORM_SCALE


def _merge_torch(m: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    big = m.max(dim=0).values
    ref = torch.where(big == -float("inf"), torch.zeros_like(big), big)
    total = (s * torch.exp(m - ref.unsqueeze(0))).sum(dim=0)
    return big, total


def accept_sampling_sharded_torch(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_logits: torch.Tensor,
    temperatures: torch.Tensor,
    vocab_start: int,
    width: int,
    gather_stacked: Callable[[torch.Tensor], torch.Tensor],
    key: int,
    offset: torch.Tensor,
    verify_lens: Optional[torch.Tensor] = None,
    target_sharded: bool = False,
    simulated_num_correct_drafts: Optional[torch.Tensor] = None,
    target_col_offset: Optional[int] = None,
    target_row_align: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch reference matching ``accept_sampling_sharded_triton``."""
    bs, slots = candidates.shape
    _, gamma, padded = draft_logits.shape
    assert slots - 1 <= gamma and target_logits.stride(1) == 1
    assert candidates.is_contiguous() and draft_logits.is_contiguous()
    assert vocab_start % 4 == 0, vocab_start
    target_off = (
        (0 if target_sharded else vocab_start)
        if target_col_offset is None
        else target_col_offset
    )
    assert 0 <= target_off <= target_logits.shape[1] - width, target_off
    assert target_row_align >= 1, target_row_align
    assert target_row_align == 1 or (
        target_logits.stride(0) % target_row_align == 0
        and target_off % target_row_align == 0
    )

    device = candidates.device
    if bs == 0:
        return (
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )

    inv_t = torch.where(
        temperatures > 0.0,
        1.0 / torch.clamp(temperatures, min=1e-5),
        torch.ones_like(temperatures),
    ).to(torch.float32)

    t_slice = target_logits[:, target_off : target_off + width].to(torch.float32)
    t_slice = t_slice.view(bs, slots, width) * inv_t[:, None, None]
    t_m = t_slice.max(dim=-1).values
    t_ref = torch.where(t_m == -float("inf"), torch.zeros_like(t_m), t_m)
    t_s = torch.exp(t_slice - t_ref.unsqueeze(-1)).sum(dim=-1)

    d_slice = draft_logits[:, : slots - 1, :width].to(torch.float32) * inv_t[:, None, None]
    d_m_valid = d_slice.max(dim=-1).values
    d_ref = torch.where(
        d_m_valid == -float("inf"), torch.zeros_like(d_m_valid), d_m_valid
    )
    d_s_valid = torch.exp(d_slice - d_ref.unsqueeze(-1)).sum(dim=-1)
    d_m = torch.full((bs, slots), -float("inf"), dtype=torch.float32, device=device)
    d_s = torch.zeros((bs, slots), dtype=torch.float32, device=device)
    if slots > 1:
        d_m[:, : slots - 1] = d_m_valid
        d_s[:, : slots - 1] = d_s_valid

    t_x = torch.full((bs, slots), -float("inf"), dtype=torch.float32, device=device)
    d_x = torch.full((bs, slots), -float("inf"), dtype=torch.float32, device=device)
    if slots > 1:
        x_local = candidates[:, 1:] - vocab_start
        own = (x_local >= 0) & (x_local < width)
        safe_x = x_local.clamp(0, max(width - 1, 0)).long().unsqueeze(-1)
        t_gathered = t_slice[:, : slots - 1].gather(-1, safe_x).squeeze(-1)
        d_gathered = d_slice.gather(-1, safe_x).squeeze(-1)
        t_x[:, : slots - 1] = torch.where(own, t_gathered, t_x[:, : slots - 1])
        d_x[:, : slots - 1] = torch.where(own, d_gathered, d_x[:, : slots - 1])

    stats = torch.zeros((bs * slots, 8), dtype=torch.float32, device=device)
    stats[:, 0] = t_m.reshape(-1)
    stats[:, 1] = t_s.reshape(-1)
    stats[:, 2] = t_x.reshape(-1)
    stats[:, 3] = d_m.reshape(-1)
    stats[:, 4] = d_s.reshape(-1)
    stats[:, 5] = d_x.reshape(-1)

    gathered_stats = gather_stacked(stats)
    world = gathered_stats.shape[0] // (bs * slots)
    gathered_stats = gathered_stats.view(world, bs, slots, 8)

    merged_t_m, merged_t_s = _merge_torch(
        gathered_stats[..., 0], gathered_stats[..., 1]
    )
    merged_d_m, merged_d_s = _merge_torch(
        gathered_stats[..., 3], gathered_stats[..., 4]
    )
    merged_t_x = gathered_stats[..., 2].max(dim=0).values
    merged_d_x = gathered_stats[..., 5].max(dim=0).values

    safe_t_s = torch.where(merged_t_s > 0.0, merged_t_s, torch.ones_like(merged_t_s))
    safe_d_s = torch.where(merged_d_s > 0.0, merged_d_s, torch.ones_like(merged_d_s))
    p_x = torch.where(
        merged_t_s > 0.0, torch.exp(merged_t_x - merged_t_m) / safe_t_s, 0.0
    )
    q_x = torch.where(
        merged_d_s > 0.0, torch.exp(merged_d_x - merged_d_m) / safe_d_s, 0.0
    )

    off = (offset.reshape(1).to(torch.int64) & 0xFFFFFFFF).to(device)
    slot_ids = torch.arange(slots, dtype=torch.int64, device=device)[None, :].expand(
        bs, slots
    )
    row_ids = torch.arange(bs, dtype=torch.int64, device=device)[:, None].expand(
        bs, slots
    )
    u_words, _, _, _ = _philox(
        key,
        slot_ids,
        row_ids,
        torch.full_like(slot_ids, _ACCEPT_STEP),
        off.expand_as(slot_ids),
    )
    u_float = _uint32_to_uniform_float_torch(u_words)
    ok = (q_x > 0.0) & (u_float * q_x < p_x)
    slot_range = torch.arange(slots, dtype=torch.int32, device=device)[None, :]
    rejected = torch.where((slot_range < slots - 1) & ~ok, slot_range, slots - 1)
    accepted = rejected.min(dim=1).values
    if simulated_num_correct_drafts is not None:
        if simulated_num_correct_drafts.numel() == 1:
            accepted = torch.full(
                (bs,),
                int(simulated_num_correct_drafts.item()),
                dtype=torch.int32,
                device=device,
            )
        else:
            accepted = simulated_num_correct_drafts[:bs].to(torch.int32).clone()

    capped = accepted.clone()
    if verify_lens is not None:
        capped = torch.minimum(accepted, verify_lens[:bs].to(torch.int32) - 1)
    cap_trim_lens = accepted - capped
    row_idx = torch.arange(bs, dtype=torch.int64, device=device)
    fixed_col = (capped + 1).clamp(max=slots - 1).long()
    fixed = torch.where(
        capped < accepted,
        candidates[row_idx, fixed_col].to(torch.int64),
        torch.full((bs,), -1, dtype=torch.int64, device=device),
    )

    # Bonus row mass on this rank's shard.
    acc_long = accepted.long()
    t_row = t_slice[row_idx, acc_long]
    t_m_row = merged_t_m[row_idx, acc_long].unsqueeze(-1)
    t_s_row = merged_t_s[row_idx, acc_long].unsqueeze(-1)
    p = torch.where(
        t_s_row > 0.0,
        torch.exp(t_row - t_m_row) / torch.where(t_s_row > 0.0, t_s_row, 1.0),
        0.0,
    )
    if simulated_num_correct_drafts is not None:
        mass = p
    else:
        residual = (accepted < slots - 1).unsqueeze(-1)
        d_acc = acc_long.clamp(max=max(slots - 2, 0))
        d_row = (
            d_slice[row_idx, d_acc]
            if slots > 1
            else torch.full_like(t_row, -float("inf"))
        )
        d_m_row = merged_d_m[row_idx, acc_long].unsqueeze(-1)
        d_s_row = merged_d_s[row_idx, acc_long].unsqueeze(-1)
        q = torch.where(
            (d_s_row > 0.0) & residual,
            torch.exp(d_row - d_m_row) / torch.where(d_s_row > 0.0, d_s_row, 1.0),
            0.0,
        )
        mass = torch.where(residual, torch.clamp(p - q, min=0.0), p)

    num_quads = (width + 3) // 4
    quads = (
        vocab_start // 4
        + torch.arange(num_quads, dtype=torch.int64, device=device)[None, :]
    ).expand(bs, num_quads)
    b_quads = torch.arange(bs, dtype=torch.int64, device=device)[:, None].expand(
        bs, num_quads
    )
    w0, w1, w2, w3 = _philox(
        key,
        quads,
        b_quads,
        torch.full_like(quads, _BONUS_STEP),
        off.expand_as(quads),
    )
    words = torch.stack((w0, w1, w2, w3), dim=-1).reshape(bs, num_quads * 4)[:, :width]
    uniform = (words.to(torch.float32) + 0.5) * _UNIFORM_SCALE
    noise = -torch.log1p(-uniform)
    has_mass = mass > 0.0
    safe_mass = torch.where(has_mass, mass, torch.ones_like(mass))
    safe_noise = torch.where(noise > 0.0, noise, torch.ones_like(noise))
    keys = torch.where(
        has_mass, torch.log(safe_mass) - torch.log(safe_noise), -float("inf")
    )

    top_val = keys.max(dim=-1).values
    col_ids = vocab_start + torch.arange(width, dtype=torch.int32, device=device)[None, :]
    top_idx = torch.where(
        keys == top_val.unsqueeze(-1), col_ids, torch.full_like(col_ids, 0x7FFFFFFF)
    ).min(dim=-1).values

    # Exchange [bs, 4] (16B-aligned) per-rank winning (key, idx) pairs.
    partial = torch.zeros((bs, 4), dtype=torch.float32, device=device)
    partial[:, 0] = top_val
    partial[:, 1] = top_idx.view(torch.float32)
    gathered_partial = gather_stacked(partial).view(world, bs, 4)
    all_vals = gathered_partial[..., 0]
    all_idxs = gathered_partial[..., 1].view(torch.int32) & 0x7FFFFFFF
    valid_cands = all_idxs != 0x7FFFFFFF
    all_vals = torch.where(valid_cands, all_vals, -float("inf"))
    best_val = all_vals.max(dim=0).values
    drawn = torch.where(
        valid_cands & (all_vals == best_val.unsqueeze(0)),
        all_idxs,
        torch.full_like(all_idxs, 0x7FFFFFFF),
    ).min(dim=0).values.to(torch.int64)

    return capped, torch.where(fixed >= 0, fixed, drawn), cap_trim_lens
