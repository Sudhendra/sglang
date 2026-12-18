"""CUDA kernel verification for EAGLE3 Combined GaaD tree and chain accept."""

import unittest
from types import SimpleNamespace

import torch
import xgrammar as xgr

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.eagle import (
    chain_accept,
    fill_bonus_tokens_func,
    prepare_verify_commit_outputs,
)
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    verify_tree_greedy_func,
)
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammar
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.grammar_mask import build_verify_grammar_mask
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_utils import _verify_outputs
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.srt.speculative.gaad_adapter import plan_model_batch
from sglang.srt.utils.device import async_h2d
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

VOCAB_SIZE = 256
PAD_TOKEN = 0
ROOT = ord("@")
WRONG = ord("!")
EOS = 127
VOCAB = [bytes([i]) for i in range(256)]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
@unittest.skipUnless(
    hasattr(xgr.GrammarMatcher, "find_jump_forward_tokens"),
    "requires XGrammar token-level jumps",
)
class TestEagleGaaDCudaVerify(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = torch.device("cuda", 0)
        torch.cuda.set_device(cls.device)
        cls.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(VOCAB, stop_token_ids=[EOS]), max_threads=1
        )
        cls.ctx_full = cls.compiler.compile_regex(r"@abcdefg")
        # Branch after 'a' between '\x00' (PAD_TOKEN) and 'b' so XGrammar stops
        # at 'a', leaving slot 2 padded with PAD_TOKEN while the grammar still
        # accepts PAD_TOKEN after 'a'.
        cls.ctx_pad_after_a = cls.compiler.compile_regex(r"@a(\x00|b)")
        cls.ctx_pad_after_root = cls.compiler.compile_regex(r"@(\x00|z)")

    def _grammar(self, ctx) -> XGrammarGrammar:
        g = XGrammarGrammar(
            matcher=xgr.GrammarMatcher(ctx),
            vocab_size=VOCAB_SIZE,
            ctx=ctx,
            override_stop_tokens=[EOS],
        )
        g.accept_token(ROOT)
        return g

    def _run_kernel_case(self, *, width: int, mask_mode: TreeMaskMode) -> None:
        device = self.device
        depth = width - 1
        bs = 5

        g0 = self._grammar(self.ctx_full)
        g1 = self._grammar(self.ctx_full)
        g2 = self._grammar(self.ctx_pad_after_a)
        g3 = self._grammar(self.ctx_pad_after_root)
        grammars = [g0, g1, g2, g3, None]

        # Row 0: full jump (valid_len = depth)
        # Row 1: budget=3 (valid_len = 2)
        # Row 2: budget=16, grammar allows '\x00' after 'a' (valid_len = 1, slot 2 padded with 0)
        # Row 3: budget=1 (valid_len = 0, grammar allows '\x00' after root)
        # Row 4: plain request (grammar=None, valid_len = min(depth, 3))
        full_letters = [ord(c) for c in "abcdefg"][:depth]
        model_rows = [
            [ord("a")] + [WRONG] * (depth - 1),
            [ord("a")] + [WRONG] * (depth - 1),
            [ord("a")] + [WRONG] * (depth - 1),
            [WRONG] * depth,
            full_letters[:depth],
        ]
        draft = async_h2d(model_rows, dtype=torch.int64, device=device)

        seq_lens = torch.tensor([1, 15, 16, 17, 127], dtype=torch.int64, device=device)
        max_kv = 256
        req_to_token = torch.arange(bs * max_kv, dtype=torch.int32, device=device).view(
            bs, max_kv
        )
        req_pool_indices = torch.arange(bs, dtype=torch.int64, device=device)

        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            has_grammar=True,
            reqs=[
                SimpleNamespace(
                    output_ids=[ROOT],
                    inflight_steps=1,
                    sampling_params=SimpleNamespace(max_new_tokens=n),
                )
                for n in (17, 4, 17, 2, 5)
            ],
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(all_greedy=True),
                grammars=grammars,
                vocab_size=VOCAB_SIZE,
            ),
            seq_lens=seq_lens,
            seq_lens_sum=int(seq_lens.sum().item()),
            req_pool_indices=req_pool_indices,
            req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
            multimodal_inputs=[None] * bs,
        )

        plan = plan_model_batch(batch, draft, topk=1, width=width)
        self.assertIsNotNone(plan)
        staged = plan.stage(device=device, dtype=draft.dtype)
        self.assertEqual(staged.tokens.dtype, draft.dtype)
        self.assertEqual(staged.valid_lens.dtype, torch.int32)
        expected_valid_lens = [depth, 2, 1, 0, min(depth, 3)]
        self.assertEqual(staged.valid_lens.tolist(), expected_valid_lens)

        verify_mask = (
            SimpleNamespace(
                mode=TreeMaskMode.QLEN_ONLY,
                is_read=True,
                buffer=None,
                fits=lambda _bs: False,
            )
            if mask_mode == TreeMaskMode.QLEN_ONLY
            else None
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=SimpleNamespace(verify_mask=verify_mask),
                model_config=SimpleNamespace(model_is_mrope=False),
            )
        )
        columns = torch.arange(depth, dtype=torch.long, device=device).repeat(bs, 1)
        kwargs = dict(
            batch=batch,
            draft_input=EagleDraftInput(
                bonus_tokens=torch.full((bs,), ROOT, dtype=torch.int64, device=device)
            ),
            parent_list=columns - 1,
            top_scores_index=columns,
            draft_tokens=draft,
            draft_probs=None,
            target_worker=target_worker,
            topk=1,
            num_steps=depth,
            num_draft_tokens=width,
            tree_mask_mode=mask_mode,
            device=str(device),
        )

        native = build_eagle_verify_input(**kwargs, use_gaad=False)
        verify = build_eagle_verify_input(**kwargs, use_gaad=True)

        if mask_mode == TreeMaskMode.QLEN_ONLY:
            self.assertIsNotNone(verify.prepared_out_cache_loc)
        else:
            self.assertIsNone(verify.prepared_out_cache_loc)

        self.assertEqual(verify.draft_token.dtype, native.draft_token.dtype)
        torch.testing.assert_close(verify.positions, native.positions)
        torch.testing.assert_close(verify.retrieve_index, native.retrieve_index)
        torch.testing.assert_close(verify.custom_mask, native.custom_mask)

        for row_idx, vlen in enumerate(expected_valid_lens):
            expected_links = [i + 1 if (i + 1) <= vlen else -1 for i in range(width)]
            self.assertEqual(
                verify.retrieve_next_token[row_idx].tolist(),
                expected_links,
                f"row={row_idx} mode={mask_mode} width={width}",
            )

        candidates = verify.draft_token.view(bs, width)
        self.assertIsNotNone(verify.host_tree)
        from_dev = HostVerifyTree.from_device(
            verify.retrieve_next_token, verify.retrieve_next_sibling, candidates
        )
        for prebuilt, copied in zip(
            verify.host_tree.resolve(), from_dev.resolve(), strict=True
        ):
            torch.testing.assert_close(prebuilt.to(torch.int64), copied.to(torch.int64))

        # Force target argmax to PAD_TOKEN=0 on every grammar-allowed pad slot
        # so any kernel ignoring retrieve_next_token would over-accept padding.
        mask = build_verify_grammar_mask(
            grammars=grammars,
            tree=verify.host_tree,
            vocab_size=VOCAB_SIZE,
            device=device,
        )
        logits = torch.full((bs * width, VOCAB_SIZE), -5.0, device=device)
        logits[:, PAD_TOKEN] = 10.0
        row4_base = 4 * width
        for s, tok_id in enumerate(full_letters[: min(depth, 3)]):
            logits[row4_base + s, tok_id] = 20.0
        logits[row4_base + min(depth, 3), WRONG] = 20.0

        mask.apply(logits)
        target = sampling_argmax(logits).view(bs, width)

        self.assertEqual(target[2, 0].item(), ord("a"))
        self.assertEqual(target[2, 1].item(), PAD_TOKEN)
        self.assertEqual(candidates[2, 2].item(), PAD_TOKEN)
        self.assertEqual(target[3, 0].item(), PAD_TOKEN)
        self.assertEqual(candidates[3, 1].item(), PAD_TOKEN)

        expected_tokens = [
            [ord(c) for c in "abcdefg"][:width]
            if width <= 7
            else [ord(c) for c in "abcdefg"] + [EOS],
            [ord("a"), ord("b"), ord("c")],
            [ord("a"), PAD_TOKEN],
            [PAD_TOKEN],
            [*full_letters[: min(depth, 3)], WRONG],
        ]

        predict, slots, counts, _ = _verify_outputs(
            rows=bs * width, bs=bs, depth=width, device=device, packed=False
        )
        verify_tree_greedy_func(
            predicts=predict,
            accept_index=slots,
            accept_token_num=counts,
            candidates=candidates,
            retrieve_index=verify.retrieve_index,
            retrieve_next_token=verify.retrieve_next_token,
            retrieve_next_sibling=verify.retrieve_next_sibling,
            target_predict=target,
        )
        self._assert_verify_matches(
            counts=counts,
            slots=slots,
            predict=predict,
            expected_tokens=expected_tokens,
            seq_lens=seq_lens,
            width=width,
            label=f"verify_tree_greedy({mask_mode.name}, w={width})",
        )

        predict2, slots2, counts2, _ = _verify_outputs(
            rows=bs * width, bs=bs, depth=width, device=device, packed=False
        )
        accept_lens2, slots2 = chain_accept(
            predict=predict2,
            accept_index=slots2,
            num_correct_drafts=counts2,
            candidates=candidates,
            retrieve_index=verify.retrieve_index,
            retrieve_next_token=verify.retrieve_next_token,
            retrieve_next_sibling=verify.retrieve_next_sibling,
            target_predict=target,
            bonus_target=target,
            simulated_acc_len=None,
            real_draft_tokens=False,
            verify=True,
            finish=True,
        )
        torch.testing.assert_close(accept_lens2, counts2 + 1)
        self._assert_verify_matches(
            counts=counts2,
            slots=slots2,
            predict=predict2,
            expected_tokens=expected_tokens,
            seq_lens=seq_lens,
            width=width,
            label=f"chain_accept({mask_mode.name}, w={width})",
        )

        for g in (g0, g1, g2, g3):
            self.assertEqual(g.accepted_tokens, [ROOT])

    def _assert_verify_matches(
        self, *, counts, slots, predict, expected_tokens, seq_lens, width, label
    ):
        bs = len(expected_tokens)
        accept_lens = counts.cpu().long() + 1
        self.assertEqual(accept_lens.tolist(), [len(x) for x in expected_tokens], label)
        slots_cpu = slots.cpu().long()
        pred_cpu = predict.cpu()
        for row_idx, exp in enumerate(expected_tokens):
            start = row_idx * width
            self.assertEqual(
                slots_cpu[row_idx, : len(exp)].tolist(),
                list(range(start, start + len(exp))),
                label,
            )
            self.assertEqual(
                pred_cpu[slots_cpu[row_idx, : len(exp)]].tolist(),
                exp,
                label,
            )
        bonus = torch.empty_like(counts)
        fill_bonus_tokens_func(predict[slots], counts + 1, bonus, width, bs)
        self.assertEqual(bonus.tolist(), [row[-1] for row in expected_tokens], label)
        new_lens, fused_bonus, (last, _track), (correct, select, ids) = (
            prepare_verify_commit_outputs(
                predict,
                slots,
                counts + 1,
                seq_lens,
                num_draft_tokens=width,
                mamba_track_interval=16,
            )
        )
        torch.testing.assert_close(fused_bonus, bonus)
        torch.testing.assert_close(new_lens, seq_lens + counts + 1)
        self.assertEqual(
            last.tolist(), [len(row) - 1 for row in expected_tokens], label
        )
        self.assertEqual(correct.tolist(), last.tolist(), label)
        self.assertEqual(ids[select].tolist(), bonus.tolist(), label)

    def test_cuda_tree_and_chain_accept_padding_cutoff(self):
        for mask_mode in (TreeMaskMode.FULL_MASK, TreeMaskMode.QLEN_ONLY):
            for width in (4, 8):
                with self.subTest(mask_mode=mask_mode.name, width=width):
                    self._run_kernel_case(width=width, mask_mode=mask_mode)

    def test_cuda_preserves_int32_draft_dtype_in_verify_input(self):
        device = self.device
        g = self._grammar(self.ctx_full)
        draft = async_h2d([[ord("a"), WRONG, WRONG]], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([8], dtype=torch.int64, device=device)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            has_grammar=True,
            reqs=[
                SimpleNamespace(
                    output_ids=[ROOT],
                    inflight_steps=1,
                    sampling_params=SimpleNamespace(max_new_tokens=16),
                )
            ],
            sampling_info=SimpleNamespace(
                facts=SimpleNamespace(all_greedy=True),
                grammars=[g],
                vocab_size=VOCAB_SIZE,
            ),
            seq_lens=seq_lens,
            seq_lens_sum=8,
            req_pool_indices=torch.tensor([0], dtype=torch.int64, device=device),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(64, dtype=torch.int32, device=device).view(
                    1, 64
                )
            ),
            multimodal_inputs=[None],
        )
        cols = torch.arange(3, dtype=torch.long, device=device).unsqueeze(0)
        verify = build_eagle_verify_input(
            batch=batch,
            draft_input=EagleDraftInput(
                bonus_tokens=torch.tensor([ROOT], dtype=torch.int32, device=device)
            ),
            parent_list=cols - 1,
            top_scores_index=cols,
            draft_tokens=draft,
            draft_probs=None,
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    attn_backend=SimpleNamespace(verify_mask=None),
                    model_config=SimpleNamespace(model_is_mrope=False),
                )
            ),
            topk=1,
            num_steps=3,
            num_draft_tokens=4,
            tree_mask_mode=TreeMaskMode.FULL_MASK,
            device=str(device),
            use_gaad=True,
        )
        self.assertEqual(verify.draft_token.dtype, torch.int32)
        self.assertEqual(
            verify.draft_token.tolist(), [ROOT, ord("a"), ord("b"), ord("c")]
        )
        self.assertEqual(verify.retrieve_next_token.tolist(), [[1, 2, 3, -1]])


if __name__ == "__main__":
    unittest.main()
