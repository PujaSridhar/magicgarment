"""LoRA, gradient checkpointing and the flow-matching loss against Hunyuan3D-2.1's real DiT code, at toy size.
Needs the Hunyuan3D-2.1 repo (MG_HY3D_REPO or third_party/) and diffusers/peft; skipped otherwise."""

import os
from pathlib import Path

import pytest
import torch

from mg.common import ROOT

repo = Path(os.environ.get("MG_HY3D_REPO", ROOT / "third_party" / "Hunyuan3D-2.1"))
pytestmark = pytest.mark.skipif(not (repo / "hy3dshape").exists(), reason="Hunyuan3D-2.1 repo not present")


def tiny_dit():
    from mg import hy3d

    hy3d.setup_path()
    from hy3dshape.models.denoisers.hunyuandit import HunYuanDiTPlain

    torch.manual_seed(0)
    return HunYuanDiTPlain(input_size=16, in_channels=8, hidden_size=64, context_dim=32, depth=6, num_heads=4,
                           text_len=9, num_moe_layers=2, num_experts=2, moe_top_k=1, qk_norm=True,
                           use_attention_pooling=False)   # as in the released config (CFG runs batch 2)


def batch(n=3):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 16, 8, generator=g), torch.randn(n, 9, 32, generator=g), torch.rand(n, generator=g)


@pytest.mark.parametrize("targets", ["attn", "attn+mlp"])
def test_lora_trains_only_adapters_through_checkpointing(targets):
    from mg import hy3d
    from mg.train import fm_loss

    dit = tiny_dit()
    base = {n: p.detach().clone() for n, p in dit.named_parameters()}
    hy3d.apply_lora(dit, rank=4, targets=targets)
    hy3d.enable_grad_checkpointing(dit)
    dit.train()
    x1, cond, t = batch()
    out0 = fm_loss(dit, x1, cond, t, noise=torch.zeros_like(x1), dtype=torch.float32)
    opt = torch.optim.AdamW([p for p in dit.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(5):
        opt.zero_grad()
        loss = fm_loss(dit, x1, cond, t, noise=torch.zeros_like(x1), dtype=torch.float32).mean()
        loss.backward()
        opt.step()
    out1 = fm_loss(dit, x1, cond, t, noise=torch.zeros_like(x1), dtype=torch.float32)
    assert out1.mean() < out0.mean()                              # it learns
    for n, p in dit.named_parameters():
        if "lora_" not in n:
            key = n.replace(".base_layer", "")
            assert torch.equal(p, base[key]), n                    # frozen weights untouched
    names = [n for n, _ in dit.named_parameters() if "lora_A" in n]
    assert any(".attn2." in n for n in names) and any(".attn1." in n for n in names)
    assert any(".mlp.fc1" in n for n in names) == (targets == "attn+mlp")
    assert not any(".moe." in n for n in names)


def test_adapter_save_load_roundtrip(tmp_path):
    from mg import hy3d

    dit = tiny_dit()
    cfg = hy3d.apply_lora(dit, rank=4, targets="attn")
    for n, p in dit.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.05)    # B starts at zero; make the adapters do something
    dit.eval()
    x1, cond, t = batch()
    with torch.no_grad():
        ref = dit(x1, t, contexts={"main": cond})
    torch.save({"lora": cfg, "state_dict": hy3d.lora_state_dict(dit), "step": 7}, tmp_path / "a.pt")

    fresh = tiny_dit().eval()
    with torch.no_grad():
        plain = fresh(x1, t, contexts={"main": cond})
    assert not torch.allclose(plain, ref)
    ck = hy3d.load_lora(fresh, tmp_path / "a.pt")
    with torch.no_grad():
        again = fresh(x1, t, contexts={"main": cond})
    assert ck["step"] == 7 and torch.allclose(again, ref, atol=1e-5)
