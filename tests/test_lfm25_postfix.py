"""LFM2.5 postfix must apply the model's final norm (model.embedding_norm)."""

import unittest

import torch


def _has_lfm2_moe() -> bool:
    try:
        from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM  # noqa: F401
    except Exception:
        return False
    return True


@unittest.skipUnless(_has_lfm2_moe(), "transformers with Lfm2Moe required")
class Lfm25PostfixNormTest(unittest.TestCase):
    def _model(self):
        from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM
        cfg = Lfm2MoeConfig(
            vocab_size=32, hidden_size=16, intermediate_size=16, moe_intermediate_size=8,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            num_experts=2, num_experts_per_tok=1, layer_types=["full_attention"],
        )
        return Lfm2MoeForCausalLM(cfg)

    def test_postfix_uses_embedding_norm_under_its_hf_name(self):
        from stratum.model.lfm25 import LFM25ForCausalLMPostfix
        model = self._model()
        postfix = LFM25ForCausalLMPostfix(model)
        self.assertIs(postfix.norm, model.model.embedding_norm)
        # Registered under the HF name so streamed NF4 builds find
        # model.embedding_norm.weight in the checkpoint.
        self.assertIn("embedding_norm.weight", dict(postfix.named_parameters()))

    def test_postfix_loss_matches_hf_loss(self):
        from stratum.model.lfm25 import LFM25ForCausalLMPostfix
        torch.manual_seed(0)
        model = self._model().eval()
        with torch.no_grad():
            model.model.embedding_norm.weight.uniform_(0.5, 2.0)
        ids = torch.randint(0, 32, (1, 9))
        with torch.no_grad():
            hidden = model.model(input_ids=ids).last_hidden_state
            ref = model(input_ids=ids, labels=ids).loss
            # Stratum's postfix receives the pre-norm output of the last layer.
            captured = {}
            h = model.model.embedding_norm.register_forward_hook(
                lambda m, a, o: captured.setdefault("pre", a[0]))
            model.model(input_ids=ids)
            h.remove()
            postfix = LFM25ForCausalLMPostfix(model, loss_token_chunk_size=4,
                                              postfix_loss_token_chunk_size=0)
            out = postfix((captured["pre"], {}, None, None, {}, ids, 0))
        self.assertTrue(torch.allclose(hidden, model.model.embedding_norm(captured["pre"])))
        torch.testing.assert_close(out.loss, ref, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
