import pytest

torch = pytest.importorskip("torch")

from tests.python.utils.accuracy import check_accuracy
from tests.python.utils.performance import check_performance

perf_shape = [(8, 129280)]


def generate_test_data(rows, vocab, dtype, precomputed_noise, full_bias=False):
    temperatures = torch.ones(rows, dtype=torch.float32)
    if rows > 1 and not full_bias:
        temperatures[::2] = 0
    return {
        "base_logits": torch.randn(rows, vocab, dtype=dtype),
        "bias": torch.randn(rows, vocab if full_bias else vocab - 3, dtype=dtype),
        "temperatures": temperatures,
        "key": 1,
        "offset": torch.zeros(1, dtype=torch.int64),
        "step": 0,
        "step_dtype": dtype,
        "exp_noise": (
            torch.rand(rows, vocab, dtype=torch.float32) + 0.1
            if precomputed_noise
            else None
        ),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,vocab",
    [
        pytest.param(1, 513, id="single-partial-tile"),
        pytest.param(8, 4097, id="batched-cross-tile"),
    ],
)
@pytest.mark.parametrize(
    "precomputed_noise", [True, False], ids=["external-noise", "philox"]
)
def test_markov_sample(rows, vocab, dtype, precomputed_noise):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    kwargs = generate_test_data(rows, vocab, dtype, precomputed_noise)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=False)


@pytest.mark.parametrize(
    "rows,vocab,dtype",
    [pytest.param(8, 129280, torch.bfloat16, id="deepseek-v4-flash-b8")],
)
def test_markov_sample_deepseek_v4_flash(rows, vocab, dtype):
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    # Full model vocabulary, BF16 logits and batch 8 as an example workload.
    kwargs = generate_test_data(rows, vocab, dtype, False, full_bias=True)
    executor = check_accuracy(markov_sample_step_triton, kwargs=kwargs)
    check_performance(executor, enable_perf=(rows, vocab) in perf_shape)


def test_markov_sample_sharded_kept_logits_without_gather_logits():
    from sgl_kernel_npu.operators.sample import markov_sample_step_triton

    device = "npu:0"
    rows, shard_w, world = 4, 1024, 2
    full_base = torch.randn(rows, shard_w * world, dtype=torch.bfloat16, device=device)
    full_bias = torch.randn(rows, shard_w * world, dtype=torch.bfloat16, device=device)
    temperatures = torch.tensor([0.0, 0.7, 1.0, 0.0], dtype=torch.float32, device=device)
    offset = torch.tensor([5], dtype=torch.int64, device=device)

    ref_logits = torch.empty_like(full_base)
    ref_tokens = markov_sample_step_triton(
        base_logits=full_base,
        bias=full_bias,
        temperatures=temperatures,
        key=42,
        offset=offset,
        step=2,
        step_dtype=torch.bfloat16,
        logits_out=ref_logits,
        impl="triton",
    )

    shard0_logits = torch.empty((rows, shard_w), dtype=torch.bfloat16, device=device)
    shard1_logits = torch.empty((rows, shard_w), dtype=torch.bfloat16, device=device)
    partials = []

    for rank, out_buf in enumerate((shard0_logits, shard1_logits)):
        start = rank * shard_w
        end = start + shard_w
        # Collect partial candidates first, then verify kept shard logits match.
        markov_sample_step_triton(
            base_logits=full_base[:, start:end].contiguous(),
            bias=full_bias[:, start:end].contiguous(),
            temperatures=temperatures,
            key=42,
            offset=offset,
            step=2,
            step_dtype=torch.bfloat16,
            vocab_start=start,
            gather=lambda p: (partials.append(p.clone()), p)[1],
            gather_logits=None,
            logits_out=out_buf,
            impl="triton",
        )

    torch.testing.assert_close(shard0_logits, ref_logits[:, :shard_w], rtol=0, atol=0)
    torch.testing.assert_close(shard1_logits, ref_logits[:, shard_w:], rtol=0, atol=0)
    # Re-run rank 0 with stacked gather across both shards and check exact token match.
    stacked_partials = torch.cat(partials, dim=0)
    sharded_tokens = markov_sample_step_triton(
        base_logits=full_base[:, :shard_w].contiguous(),
        bias=full_bias[:, :shard_w].contiguous(),
        temperatures=temperatures,
        key=42,
        offset=offset,
        step=2,
        step_dtype=torch.bfloat16,
        vocab_start=0,
        gather=lambda _p: stacked_partials,
        gather_logits=None,
        logits_out=shard0_logits,
        impl="triton",
    )
    assert torch.equal(sharded_tokens, ref_tokens)
