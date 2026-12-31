import threading

import pytest

torch = pytest.importorskip("torch")


def _make_sharded_inputs(
    bs=6,
    slots=6,
    vocab=4096,
    dtype=torch.bfloat16,
    device="npu:0",
    seed=17,
):
    gamma = slots - 1
    gen = torch.Generator(device=device).manual_seed(seed)
    target = torch.randn((bs * slots, vocab), dtype=dtype, device=device, generator=gen) * 2.5
    draft = torch.randn((bs, gamma, vocab), dtype=dtype, device=device, generator=gen) * 2.5
    candidates = torch.randint(0, vocab, (bs, slots), dtype=torch.int64, device=device, generator=gen)
    temperatures = torch.linspace(0.5, 1.5, bs, dtype=torch.float32, device=device)
    offset = torch.tensor([3], dtype=torch.int64, device=device)
    return target, draft, candidates, temperatures, offset


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("target_sharded", [False, True])
@pytest.mark.parametrize("use_cutoff", [False, True])
@pytest.mark.parametrize("use_sim", [False, True])
def test_accept_sampling_sharded_triton_matches_torch_native(
    dtype, target_sharded, use_cutoff, use_sim
):
    from sgl_kernel_npu.operators.speculative import accept_sampling_sharded

    device = "npu:0"
    bs, slots, vocab = 6, 6, 4096
    target, draft, candidates, temperatures, offset = _make_sharded_inputs(
        bs=bs, slots=slots, vocab=vocab, dtype=dtype, device=device
    )
    verify_lens = (
        torch.tensor([1, 2, 4, 6, 3, 5], dtype=torch.int32, device=device)
        if use_cutoff
        else None
    )
    sim_lens = (
        torch.tensor([0, 3, 5, 2, 4, 1], dtype=torch.int32, device=device)
        if use_sim
        else None
    )

    kw = dict(
        candidates=candidates,
        target_logits=target,
        draft_logits=draft,
        temperatures=temperatures,
        vocab_start=0,
        width=vocab,
        gather_stacked=lambda t: t,
        key=1234567,
        offset=offset,
        verify_lens=verify_lens,
        target_sharded=target_sharded,
        simulated_num_correct_drafts=sim_lens,
    )
    triton_out = accept_sampling_sharded(**kw, impl="triton")
    ref_out = accept_sampling_sharded(**kw, impl="torch_native")
    for got, want in zip(triton_out, ref_out):
        assert got.dtype == want.dtype
        assert torch.equal(got, want)


def test_accept_sampling_sharded_multi_rank_matches_single_rank():
    from sgl_kernel_npu.operators.speculative import accept_sampling_sharded

    device = "npu:0"
    bs, slots, world, shard_w = 4, 6, 4, 1024
    vocab = world * shard_w
    target, draft, candidates, temperatures, offset = _make_sharded_inputs(
        bs=bs, slots=slots, vocab=vocab, dtype=torch.bfloat16, device=device, seed=29
    )

    ref = accept_sampling_sharded(
        candidates=candidates,
        target_logits=target,
        draft_logits=draft,
        temperatures=temperatures,
        vocab_start=0,
        width=vocab,
        gather_stacked=lambda t: t,
        key=7654321,
        offset=offset,
        target_sharded=False,
    )

    barrier = threading.Barrier(world)
    slots_buf = [None] * world
    outputs = [None] * world
    errors = []

    def _worker(rank):
        try:
            torch.npu.set_device(device)
            start = rank * shard_w
            end = start + shard_w

            def _gather_stacked(local):
                slots_buf[rank] = local.clone()
                barrier.wait()
                stacked = torch.cat(slots_buf, dim=0)
                barrier.wait()
                return stacked

            outputs[rank] = accept_sampling_sharded(
                candidates=candidates,
                target_logits=target[:, start:end].contiguous(),
                draft_logits=draft[:, :, start:end].contiguous(),
                temperatures=temperatures,
                vocab_start=start,
                width=shard_w,
                gather_stacked=_gather_stacked,
                key=7654321,
                offset=offset,
                target_sharded=True,
            )
        except BaseException as exc:
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"worker errors: {errors}"
    for rank_out in outputs:
        for got, want in zip(rank_out, ref):
            assert torch.equal(got, want)
