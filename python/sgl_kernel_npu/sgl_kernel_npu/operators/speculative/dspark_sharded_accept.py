"""Public DSpark sharded rejection sampling operator and backend registration."""

from ..utils.registry import get_impl_by_name, register_impl, register_operator

_triton_fn = None
_torch_native_fn = None


@register_impl("speculative.accept_sampling_sharded", "auto")
@register_impl("speculative.accept_sampling_sharded", "triton")
def _triton_impl(**kwargs):
    global _triton_fn
    if _triton_fn is None:
        from ...implementation.triton.speculative.dspark_sharded_accept import (
            accept_sampling_sharded_triton,
        )

        _triton_fn = accept_sampling_sharded_triton
    return _triton_fn(**kwargs)


@register_impl("speculative.accept_sampling_sharded", "torch_native")
def _torch_native_impl(**kwargs):
    global _torch_native_fn
    if _torch_native_fn is None:
        from ...implementation.torch_native.speculative.dspark_sharded_accept import (
            accept_sampling_sharded_torch,
        )

        _torch_native_fn = accept_sampling_sharded_torch
    return _torch_native_fn(**kwargs)


@register_operator("speculative.accept_sampling_sharded")
def accept_sampling_sharded(
    *,
    candidates,
    target_logits,
    draft_logits,
    temperatures,
    vocab_start,
    width,
    gather_stacked,
    key,
    offset,
    verify_lens=None,
    target_sharded=False,
    simulated_num_correct_drafts=None,
    target_col_offset=None,
    target_row_align=1,
    impl="auto",
):
    """Run DSpark rejection sampling over vocabulary shards on NPU.

    Exchanges compact per-row softmax statistics and per-block bonus candidates
    via ``gather_stacked`` instead of gathering full-vocabulary logits.
    """
    return get_impl_by_name("speculative.accept_sampling_sharded", impl)(
        candidates=candidates,
        target_logits=target_logits,
        draft_logits=draft_logits,
        temperatures=temperatures,
        vocab_start=vocab_start,
        width=width,
        gather_stacked=gather_stacked,
        key=key,
        offset=offset,
        verify_lens=verify_lens,
        target_sharded=target_sharded,
        simulated_num_correct_drafts=simulated_num_correct_drafts,
        target_col_offset=target_col_offset,
        target_row_align=target_row_align,
    )
