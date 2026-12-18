"""CPU unit tests for EAGLE3 Combined GaaD integration and pruned-vocab rescue."""

import unittest
import unittest.mock
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import xgrammar as xgr

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_worker_common import (
    build_eagle_verify_input,
    run_eagle_verify,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

EOS = 127
EXTRA = [b'{"', b"</tool_call>"]
VOCAB = [bytes([i]) for i in range(256)] + EXTRA
MERGED_OPEN, TOOL_END = range(256, len(VOCAB))


def _fake_build_chain_tree_kernel(
    parent_list,
    top_scores_index,
    seq_lens,
    tree_mask,
    positions,
    retrieve_index,
    retrieve_next_token,
    retrieve_next_sibling,
    topk,
    spec_steps,
    num_verify_tokens,
    tree_mask_mode,
):
    del parent_list, top_scores_index, tree_mask, topk, spec_steps, tree_mask_mode
    bs = seq_lens.numel()
    width = num_verify_tokens
    offsets = torch.arange(width, dtype=torch.long, device=seq_lens.device)
    positions.copy_((seq_lens[:, None] + offsets[None, :]).flatten())
    retrieve_index.copy_(
        torch.arange(bs * width, dtype=torch.long, device=seq_lens.device).view(
            bs, width
        )
    )
    links = torch.where(offsets + 1 < width, offsets + 1, -1)
    retrieve_next_token.copy_(links.unsqueeze(0).expand(bs, width))
    retrieve_next_sibling.fill_(-1)


class _Req:
    def __init__(self, *, output_ids=(ord("@"),), max_new_tokens=16, inflight_steps=1):
        self.output_ids = list(output_ids)
        self.sampling_params = NS(max_new_tokens=max_new_tokens)
        self.inflight_steps = inflight_steps


def _make_batch(
    grammars,
    *,
    reqs=None,
    all_greedy=True,
    has_grammar=None,
    forward_mode=ForwardMode.DECODE,
):
    bs = len(grammars)
    if reqs is None:
        reqs = [_Req() for _ in range(bs)]
    if has_grammar is None:
        has_grammar = any(g is not None for g in grammars)
    return NS(
        forward_mode=forward_mode,
        has_grammar=has_grammar,
        reqs=reqs,
        sampling_info=NS(
            facts=NS(all_greedy=all_greedy),
            grammars=list(grammars),
            vocab_size=len(VOCAB),
        ),
        seq_lens=torch.full((bs,), 8, dtype=torch.long),
        seq_lens_sum=8 * bs,
    )


def _dummy_target_worker():
    return NS(model_runner=NS(attn_backend=NS(verify_mask=None)))


def _chain_kwargs(batch, draft_tokens, *, root=ord("@"), topk=1, draft_probs=None):
    bs, steps = draft_tokens.shape
    width = steps + 1
    columns = torch.arange(steps, dtype=torch.long).repeat(bs, 1)
    return dict(
        batch=batch,
        draft_input=EagleDraftInput(
            bonus_tokens=torch.full((bs,), root, dtype=torch.long)
        ),
        parent_list=columns - 1,
        top_scores_index=columns,
        draft_tokens=draft_tokens,
        draft_probs=draft_probs,
        target_worker=_dummy_target_worker(),
        topk=topk,
        num_steps=steps,
        num_draft_tokens=width,
        tree_mask_mode=TreeMaskMode.FULL_MASK,
        device="cpu",
    )


class TestEagleGaaDIntegration(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(VOCAB, stop_token_ids=[EOS]), max_threads=1
        )

    def _grammar(self, regex: str, *, root: int = ord("@")) -> XGrammarGrammar:
        ctx = self.compiler.compile_regex(regex)
        g = XGrammarGrammar(xgr.GrammarMatcher(ctx), len(VOCAB), ctx, [EOS])
        g.accept_token(root)
        return g

    @unittest.skipUnless(
        hasattr(xgr.GrammarMatcher, "find_jump_forward_tokens"),
        "requires XGrammar token-level jumps",
    )
    def test_pruned_vocab_oov_rescue_and_padding_cutoff(self):
        # Pruned draft vocabulary excludes MERGED_OPEN ('{"') and TOOL_END ('</tool_call>'),
        # while retaining byte-level '{', '!', 'a', 'b', 'c'.
        hot_token_id = torch.tensor(
            [ord("{"), ord("!"), ord("a"), ord("b"), ord("c")], dtype=torch.long
        )
        # Draft-vocab predictions (indices into hot_token_id):
        # Row 0: ['!', '!', '!'] -> invalid at OOV '{"' boundary; GaaD rescues MERGED_OPEN.
        # Row 1: ['{', '!', '!'] -> valid byte prefix '{'; model-first keeps '{' then appends '"'.
        # Row 2: ['a', '!', '!'] -> budget >= 3, grammar allows '\x00' (pad_token=0) after 'a';
        #        plan length is 1 so limit_children must cut off the grammar-valid pad at slot 2.
        # Row 3: ['!', '!', '!'] -> max_new_tokens exhausted (budget=1); valid_lens=0 -> all -1.
        # Row 4: ['a', 'b', 'c'] -> plain request (grammar=None); keeps mapped target tokens.
        draft_vocab_ids = torch.tensor(
            [
                [1, 1, 1],
                [0, 1, 1],
                [2, 1, 1],
                [1, 1, 1],
                [2, 3, 4],
            ],
            dtype=torch.long,
        )

        for draft_dtype in (torch.int32, torch.long):
            with self.subTest(draft_dtype=draft_dtype):
                mapped_draft_tokens = hot_token_id[draft_vocab_ids].to(draft_dtype)
                g0 = self._grammar(r'@\{"[xy]')
                g1 = self._grammar(r'@\{"[xy]')
                g2 = self._grammar(r"@a(\x00|b)")
                g3 = self._grammar(r"@\x00[xy]")
                batch = _make_batch(
                    [g0, g1, g2, g3, None],
                    reqs=[
                        _Req(max_new_tokens=16),
                        _Req(max_new_tokens=16),
                        _Req(max_new_tokens=16),
                        _Req(max_new_tokens=2),  # 1 root + 1 bonus -> 0 drafts
                        _Req(max_new_tokens=16),
                    ],
                )
                kwargs = _chain_kwargs(batch, mapped_draft_tokens)

                with patch(
                    "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient_func",
                    side_effect=_fake_build_chain_tree_kernel,
                ):
                    native = build_eagle_verify_input(**kwargs, use_gaad=False)
                    combined = build_eagle_verify_input(**kwargs, use_gaad=True)

                self.assertIsNone(native.host_tree)
                self.assertEqual(combined.draft_token.dtype, native.draft_token.dtype)
                self.assertTrue(torch.equal(combined.positions, native.positions))
                self.assertTrue(
                    torch.equal(combined.retrieve_index, native.retrieve_index)
                )
                self.assertTrue(torch.equal(combined.custom_mask, native.custom_mask))
                self.assertEqual(
                    native.draft_token.view(5, 4)[:, 1:].tolist(),
                    mapped_draft_tokens.tolist(),
                )
                self.assertEqual(
                    native.retrieve_next_token.tolist(), [[1, 2, 3, -1]] * 5
                )

                candidates = combined.draft_token.view(5, 4)
                # Row 0 rescued OOV MERGED_OPEN (outside hot_token_id) at slot 1.
                self.assertEqual(candidates[0].tolist(), [ord("@"), MERGED_OPEN, 0, 0])
                self.assertEqual(
                    combined.retrieve_next_token[0].tolist(), [1, -1, -1, -1]
                )
                # Row 1 kept grammar-valid prefix '{' and appended '"' via XGrammar jump.
                self.assertEqual(
                    candidates[1].tolist(), [ord("@"), ord("{"), ord('"'), 0]
                )
                self.assertEqual(
                    combined.retrieve_next_token[1].tolist(), [1, 2, -1, -1]
                )
                # Row 2 has budget >= 3 and accepts '\x00' after 'a', yet slot 2 is masked.
                self.assertEqual(candidates[2].tolist(), [ord("@"), ord("a"), 0, 0])
                self.assertEqual(
                    combined.retrieve_next_token[2].tolist(), [1, -1, -1, -1]
                )
                # Row 3 has budget=1 (only root verified): padding token 0 is unreachable.
                self.assertEqual(candidates[3].tolist(), [ord("@"), 0, 0, 0])
                self.assertEqual(
                    combined.retrieve_next_token[3].tolist(), [-1, -1, -1, -1]
                )
                # Row 4 (plain request) preserved its mapped model drafts intact.
                self.assertEqual(
                    candidates[4].tolist(), [ord("@"), ord("a"), ord("b"), ord("c")]
                )
                self.assertEqual(
                    combined.retrieve_next_token[4].tolist(), [1, 2, 3, -1]
                )
                # Live matchers were never mutated during planning.
                for grammar in (g0, g1, g2, g3):
                    self.assertEqual(grammar.accepted_tokens, [ord("@")])
                # Pre-built host_tree matches the device tree links and tokens.
                self.assertIsNotNone(combined.host_tree)
                from_dev = HostVerifyTree.from_device(
                    combined.retrieve_next_token,
                    combined.retrieve_next_sibling,
                    candidates,
                )
                for prebuilt, copied in zip(
                    combined.host_tree.resolve(), from_dev.resolve(), strict=True
                ):
                    torch.testing.assert_close(prebuilt, copied)

    @unittest.skipUnless(
        hasattr(xgr.GrammarMatcher, "find_jump_forward_tokens"),
        "requires XGrammar token-level jumps",
    )
    def test_pruned_vocab_rescues_oov_tool_call_closing_token(self):
        hot_token_id = torch.tensor([ord("}"), ord("\n"), ord('"')], dtype=torch.long)
        # Pruned drafter cannot emit TOOL_END ('</tool_call>'); proposes '}' instead.
        mapped_draft_tokens = hot_token_id[torch.tensor([[0, 1, 2]], dtype=torch.long)]
        g = self._grammar(r"@</tool_call>")
        batch = _make_batch([g])
        kwargs = _chain_kwargs(
            batch,
            mapped_draft_tokens,
            draft_probs=torch.ones(1, 3, len(VOCAB)),
        )

        with patch(
            "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient_func",
            side_effect=_fake_build_chain_tree_kernel,
        ):
            verify = build_eagle_verify_input(**kwargs, use_gaad=True)

        self.assertIsNone(verify.draft_probs)
        self.assertEqual(
            verify.draft_token.view(1, 4).tolist(), [[ord("@"), TOOL_END, 0, 0]]
        )
        self.assertEqual(verify.retrieve_next_token.tolist(), [[1, -1, -1, -1]])

    def test_ineligible_and_idle_batches_bypass_gaad(self):
        draft_tokens = torch.tensor([[ord("a"), ord("b"), ord("c")]], dtype=torch.long)
        cases = [
            (
                "use_gaad=False",
                dict(use_gaad=False),
                _make_batch([self._grammar("@abc")]),
            ),
            (
                "no_grammar",
                dict(use_gaad=True),
                _make_batch([None], has_grammar=False),
            ),
            (
                "non_greedy",
                dict(use_gaad=True),
                _make_batch([self._grammar("@abc")], all_greedy=False),
            ),
            (
                "topk>1",
                dict(use_gaad=True, topk=2),
                _make_batch([self._grammar("@abc")]),
            ),
            (
                "inflight>1",
                dict(use_gaad=True),
                _make_batch([self._grammar("@abc")], reqs=[_Req(inflight_steps=2)]),
            ),
        ]
        for label, extra, batch in cases:
            with self.subTest(label=label):
                topk = extra.pop("topk", 1)
                kwargs = _chain_kwargs(batch, draft_tokens, topk=topk)
                with patch(
                    "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient_func",
                    side_effect=_fake_build_chain_tree_kernel,
                ):
                    verify = build_eagle_verify_input(**kwargs, **extra)
                self.assertIsNone(verify.host_tree)
                self.assertEqual(
                    verify.draft_token.view(1, 4)[:, 1:].tolist(),
                    draft_tokens.tolist(),
                )

        # Idle batch exits before planning.
        idle_batch = _make_batch([self._grammar("@abc")], forward_mode=ForwardMode.IDLE)
        with patch(
            "sglang.srt.speculative.gaad_adapter.plan_model_batch",
            side_effect=AssertionError("idle batch must not plan"),
        ):
            idle_verify = build_eagle_verify_input(
                **_chain_kwargs(idle_batch, draft_tokens), use_gaad=True
            )
        self.assertIsNone(idle_verify.host_tree)

    @unittest.skipUnless(
        hasattr(xgr.GrammarMatcher, "find_jump_forward_tokens"),
        "requires XGrammar token-level jumps",
    )
    def test_per_row_unresolved_fallback_and_plain_oob_truncation(self):
        # Row 0: active grammar (inflight_steps=1) rescues OOV MERGED_OPEN.
        # Row 1: unresolved overlapped grammar (inflight_steps=2, no pending)
        #        falls back to root-only (valid_len=0) without blocking Row 0.
        # Row 2: plain request with an out-of-range token ID truncates after
        #        its valid prefix instead of failing or keeping the suffix.
        g0 = self._grammar(r'@\{"[xy]')
        g1 = self._grammar(r"@abc")
        batch = _make_batch(
            [g0, g1, None],
            reqs=[
                _Req(inflight_steps=1),
                _Req(inflight_steps=2),
                _Req(inflight_steps=1),
            ],
        )
        draft_tokens = torch.tensor(
            [
                [ord("!"), ord("!"), ord("!")],
                [ord("a"), ord("b"), ord("c")],
                [ord("a"), len(VOCAB), ord("c")],
            ],
            dtype=torch.long,
        )
        with patch(
            "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient_func",
            side_effect=_fake_build_chain_tree_kernel,
        ):
            verify = build_eagle_verify_input(
                **_chain_kwargs(batch, draft_tokens), use_gaad=True
            )

        # Row 1 has inflight_steps > 1, so host_tree defers to device copy.
        self.assertIsNone(verify.host_tree)
        candidates = verify.draft_token.view(3, 4)
        self.assertEqual(candidates[0].tolist(), [ord("@"), MERGED_OPEN, 0, 0])
        self.assertEqual(verify.retrieve_next_token[0].tolist(), [1, -1, -1, -1])
        self.assertEqual(candidates[1].tolist(), [ord("@"), 0, 0, 0])
        self.assertEqual(verify.retrieve_next_token[1].tolist(), [-1, -1, -1, -1])
        self.assertEqual(candidates[2].tolist(), [ord("@"), ord("a"), 0, 0])
        self.assertEqual(verify.retrieve_next_token[2].tolist(), [1, -1, -1, -1])
        for grammar in (g0, g1):
            self.assertEqual(grammar.accepted_tokens, [ord("@")])

    def test_missing_output_ids_leaves_host_tree_none_for_device_fallback(self):
        batch = _make_batch([self._grammar("@abc")], reqs=[_Req(output_ids=())])
        draft_tokens = torch.tensor([[ord("a"), ord("b"), ord("c")]], dtype=torch.long)
        with patch(
            "sglang.srt.speculative.eagle_utils.build_tree_kernel_efficient_func",
            side_effect=_fake_build_chain_tree_kernel,
        ):
            verify = build_eagle_verify_input(
                **_chain_kwargs(batch, draft_tokens), use_gaad=True
            )
        self.assertIsNone(verify.host_tree)

    def test_run_eagle_verify_reuses_prebuilt_host_tree_and_falls_back(self):
        class _StopAfterAdjust(Exception):
            pass

        for with_prebuilt in (True, False):
            with self.subTest(with_prebuilt=with_prebuilt):
                prebuilt = (
                    HostVerifyTree.from_host(
                        torch.tensor([[1, -1]], dtype=torch.long),
                        torch.tensor([[-1, -1]], dtype=torch.long),
                        torch.tensor([[ord("@"), ord("a")]], dtype=torch.long),
                    )
                    if with_prebuilt
                    else None
                )
                verify_input = EagleVerifyInput(
                    draft_token=torch.tensor([ord("@"), ord("a")], dtype=torch.long),
                    custom_mask=torch.ones(4, dtype=torch.bool),
                    positions=torch.tensor([1, 2], dtype=torch.long),
                    retrieve_index=torch.tensor([[0, 1]], dtype=torch.long),
                    retrieve_next_token=torch.tensor([[1, -1]], dtype=torch.long),
                    retrieve_next_sibling=torch.tensor([[-1, -1]], dtype=torch.long),
                    retrieve_cum_len=None,
                    spec_steps=1,
                    topk=1,
                    draft_token_num=2,
                    capture_hidden_mode=None,
                    seq_lens_sum=1,
                    seq_lens_cpu=torch.tensor([1], dtype=torch.long),
                    host_tree=prebuilt,
                )
                seen_host_trees = []

                def _adjust(logits_output, *, host_tree, barrier):
                    del logits_output, barrier
                    seen_host_trees.append(host_tree)
                    raise _StopAfterAdjust

                bound_verify = NS(needs_host_tree=True, adjust=_adjust)
                target_worker = NS(
                    model_runner=NS(
                        attn_backend=NS(verify_mask=None),
                        sampling_pipeline=NS(bind_verify=lambda *a, **kw: bound_verify),
                    ),
                    forward_batch_generation=lambda **kw: NS(logits_output=NS()),
                )
                batch = NS(
                    spec_info=verify_input,
                    seq_lens=torch.tensor([1], dtype=torch.long),
                    input_ids=torch.tensor([ord("@")], dtype=torch.long),
                    out_cache_loc=torch.tensor([0], dtype=torch.long),
                )
                kv_alloc = NS(get_kvcache=lambda: NS())

                with (
                    patch(
                        "sglang.srt.speculative.eagle_worker_common.record_stream_for_v2_verify"
                    ),
                    patch(
                        "sglang.srt.speculative.eagle_worker_common.record_stream_each"
                    ),
                    patch(
                        "sglang.srt.speculative.eagle_worker_common.eagle_prepare_for_verify",
                        return_value=(NS(), False),
                    ),
                    patch.object(
                        HostVerifyTree,
                        "from_device",
                        wraps=HostVerifyTree.from_device,
                    ) as spy_from_device,
                    self.assertRaises(_StopAfterAdjust),
                ):
                    run_eagle_verify(
                        batch,
                        speculative_runtime_hooks=None,
                        target_worker=target_worker,
                        req_to_token_pool=None,
                        token_to_kv_pool_allocator=kv_alloc,
                        plan_stream=None,
                        plan_stream_ctx=unittest.mock.MagicMock(),
                        topk=1,
                        num_draft_tokens=2,
                        device="cpu",
                        finalize_tree_path=True,
                    )

                if with_prebuilt:
                    spy_from_device.assert_not_called()
                    self.assertIs(seen_host_trees[0], prebuilt)
                else:
                    spy_from_device.assert_called_once()
                    self.assertIsInstance(seen_host_trees[0], HostVerifyTree)

    def test_grammar_needs_sync_for_eagle3_gaad_and_standalone_gaad(self):
        active_grammar = self._grammar("@abc")
        finished_grammar = self._grammar("@abc")
        finished_grammar.finished = True

        # Plain EAGLE3 keeps overlap; EAGLE3 + speculative_gaad syncs only
        # greedy batches with an active plannable grammar.
        eagle_grammar = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=True),
                grammars=[active_grammar],
                custom_logit_processors=[
                    NS(processor=NS(supports_uncommitted_output_ids=True))
                ],
            ),
        )
        eagle_first_row_processor = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=True),
                grammars=[active_grammar],
                custom_logit_processors=[
                    NS(processor=NS(supports_uncommitted_output_ids=False))
                ],
            ),
        )
        eagle_mixed = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar), NS(grammar=None)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=False),
                grammars=[active_grammar, None],
            ),
        )
        eagle_non_greedy = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar)],
            sampling_info=NS(
                facts=NS(all_greedy=False, custom_logit_processor=False),
                grammars=[active_grammar],
            ),
        )
        eagle_inactive_grammar = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=finished_grammar)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=False),
                grammars=[finished_grammar],
            ),
        )
        eagle_no_sampling_info = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar)],
            sampling_info=None,
        )
        eagle_plain = NS(
            has_grammar=False,
            spec_algorithm=SpeculativeAlgorithm.EAGLE3,
            gaad_decode_only=False,
            reqs=[NS(grammar=None)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=False),
                grammars=None,
            ),
        )
        no_spec_grammar = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            gaad_decode_only=False,
            reqs=[NS(grammar=active_grammar)],
            sampling_info=NS(
                facts=NS(all_greedy=True, custom_logit_processor=False),
                grammars=[active_grammar],
            ),
        )
        with published_topology(speculative_algorithm="EAGLE3", speculative_gaad=False):
            self.assertFalse(ScheduleBatch.grammar_needs_sync(eagle_grammar))
        with published_topology(speculative_algorithm="EAGLE3", speculative_gaad=True):
            self.assertTrue(ScheduleBatch.grammar_needs_sync(eagle_grammar))
            self.assertTrue(ScheduleBatch.grammar_needs_sync(eagle_mixed))
            self.assertFalse(ScheduleBatch.grammar_needs_sync(eagle_non_greedy))
            self.assertFalse(ScheduleBatch.grammar_needs_sync(eagle_inactive_grammar))
            self.assertFalse(ScheduleBatch.grammar_needs_sync(eagle_no_sampling_info))
            self.assertFalse(ScheduleBatch.grammar_needs_sync(eagle_plain))
            self.assertFalse(ScheduleBatch.grammar_needs_sync(no_spec_grammar))
            # Custom logit processor sync predicate remains independent.
            self.assertFalse(
                ScheduleBatch.custom_logit_processor_needs_sync(
                    eagle_grammar, mixed_chunk=False
                )
            )
            self.assertTrue(
                ScheduleBatch.custom_logit_processor_needs_sync(
                    eagle_grammar, mixed_chunk=True
                )
            )
            self.assertTrue(
                ScheduleBatch.custom_logit_processor_needs_sync(
                    eagle_first_row_processor, mixed_chunk=False
                )
            )

        # Standalone GAAD preserves PR2 mixed decode_only overlap behavior.
        gaad_mixed_decode = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.GAAD,
            gaad_decode_only=True,
            reqs=[NS(grammar=object()), NS(grammar=None)],
        )
        gaad_mixed_verify = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.GAAD,
            gaad_decode_only=False,
            reqs=[NS(grammar=object()), NS(grammar=None)],
        )
        gaad_pure_grammar = NS(
            has_grammar=True,
            spec_algorithm=SpeculativeAlgorithm.GAAD,
            gaad_decode_only=True,
            reqs=[NS(grammar=object())],
        )
        with published_topology(speculative_algorithm="GAAD", speculative_gaad=False):
            self.assertFalse(ScheduleBatch.grammar_needs_sync(gaad_mixed_decode))
            self.assertTrue(ScheduleBatch.grammar_needs_sync(gaad_mixed_verify))
            self.assertTrue(ScheduleBatch.grammar_needs_sync(gaad_pure_grammar))


if __name__ == "__main__":
    unittest.main()
