"""Shape and parameter-count sanity checks for the reference implementation."""

import torch

from tardigrad.config import ModelConfig
from tardigrad.model import TardiGrad


def test_param_count_is_about_100m():
    model = TardiGrad(ModelConfig())
    total = model.num_params()
    assert 95e6 < total < 115e6, total


def test_tied_embeddings_share_storage():
    model = TardiGrad(ModelConfig())
    assert model.lm_head.weight is model.embed.weight


def test_forward_shape_and_loss():
    cfg = ModelConfig(vocab_size=256, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=32)
    model = TardiGrad(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_causal_mask_hides_future_tokens():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=32)
    model = TardiGrad(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx[:, :8])
    # changing tokens after position 7 must not move logits at or before it
    assert torch.allclose(a[:, :8], b, atol=1e-5)


def test_generate_extends_sequence():
    cfg = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden=128, max_seq_len=32)
    model = TardiGrad(cfg).eval()
    out = model.generate(torch.zeros((1, 4), dtype=torch.long), max_new_tokens=5)
    assert out.shape == (1, 9)
