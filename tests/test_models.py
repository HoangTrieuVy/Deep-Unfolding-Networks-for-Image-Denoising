import copy
from pathlib import Path

import pytest
import torch

import legacy_reference as legacy
from unfolded_denoising.checkpoints import (convert_legacy_state_dict, infer_legacy_shape,
                                            load_legacy_checkpoint, load_weights)
from unfolded_denoising.models import (MODELS, UnfoldedCP, UnfoldedScCP, build_model,
                                       count_parameters)

ROOT = Path(__file__).resolve().parents[1]
LEGACY = {
    "DnCNN": legacy.DnCNN,
    "unfolded_ISTA": legacy.unfolded_ISTA,
    "unfolded_FISTA": legacy.unfolded_FISTA,
    "unfolded_CP": legacy.unfolded_CP_v3,
    "unfolded_ScCP": legacy.unfolded_CP_v2,
}


@pytest.mark.parametrize("name", MODELS)
def test_shape_and_finite(name):
    model = build_model(name, K=4, F=8)
    z = torch.rand(2, 3, 17, 23)
    y = model(z)
    assert y.shape == z.shape and torch.isfinite(y).all()


def test_parameter_counts_match_paper_setting():
    # Section III-C: K=13, |F|=21 for the unfolded nets, K=9, |F|=13 for DnCNN,
    # "~14800 parameters" each.
    counts = {n: count_parameters(build_model(n, *((9, 13) if n == "DnCNN" else (13, 21))))
              for n in MODELS}
    assert counts == {"DnCNN": 14758, "unfolded_ISTA": 14742, "unfolded_FISTA": 14754,
                      "unfolded_CP": 14755, "unfolded_ScCP": 14743}


@pytest.mark.parametrize("name", MODELS)
def test_matches_legacy_forward(name):
    """Random legacy weights -> converted -> same output as the original code."""
    torch.manual_seed(0)
    K, F = (3, 6) if name == "DnCNN" else (5, 7)
    old = LEGACY[name](K, F)
    with torch.no_grad():  # move scalars away from their initial value 1
        for n, p in old.named_parameters():
            if n in ("multip", "sigma", "alpha"):
                p.uniform_(0.2, 1.5)
    old.eval()
    new = build_model(name, K, F).eval()
    new.load_state_dict(convert_legacy_state_dict(name, old.state_dict(), K))
    z = torch.rand(2, 3, 16, 16)
    with torch.no_grad():
        if name == "unfolded_ScCP":
            old(z)  # first call writes the schedule into the parameters
            old.alpha[-1] = 1 / torch.sqrt(1 + 2 * old.sigma[-1])  # see UnfoldedScCP docstring
        expected = old(z)
        got = new(z)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_forward_has_no_side_effects():
    model = UnfoldedScCP(K=5, F=4)
    with torch.no_grad():
        model.sigma0.fill_(0.7)
    before = copy.deepcopy(model.state_dict())
    model(torch.rand(1, 3, 8, 8))
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_sccp_schedule():
    model = UnfoldedScCP(K=4, F=2)
    with torch.no_grad():
        model.sigma0.fill_(0.5)
    s = model.step_sizes()
    for k in range(3):
        assert s[k + 1].item() == pytest.approx(s[k].item() / (1 + 2 * s[k].item()) ** 0.5)
    s.sum().backward()  # the whole schedule is differentiable w.r.t. sigma0
    assert model.sigma0.grad is not None and model.sigma0.grad != 0


def test_cp_paper_extrapolation_differs():
    torch.manual_seed(0)
    a = UnfoldedCP(K=3, F=4)
    b = UnfoldedCP(K=3, F=4, extrapolation="paper")
    b.load_state_dict(a.state_dict())
    z = torch.rand(1, 3, 8, 8)
    assert not torch.allclose(a(z), b(z))


# --------------------------------------------------------------------------- #
# Released weights
# --------------------------------------------------------------------------- #
PRETRAINED = sorted((ROOT / "pretrained").glob("*.pt"))


@pytest.mark.parametrize("path", PRETRAINED, ids=lambda p: p.stem)
def test_pretrained_weights_load_safely(path):
    model = load_weights(path)  # weights_only=True inside
    y = model(torch.rand(1, 3, 32, 32))
    assert torch.isfinite(y).all()


LEGACY_CKPTS = sorted((ROOT / "checkpoints").glob("unfolded_*/*/checkpoint.pth.tar")) + \
    sorted((ROOT / "checkpoints").glob("DnCNN/*/checkpoint.pth.tar"))


@pytest.mark.parametrize("path", LEGACY_CKPTS, ids=lambda p: p.parent.name)
def test_legacy_checkpoints_match_original_code(path):
    from unfolded_denoising.checkpoints import parse_legacy_config

    name = parse_legacy_config(path.parent / "config.txt")["model"]
    state = load_legacy_checkpoint(path)["Net"]
    K, F = infer_legacy_shape(name, state)
    old = LEGACY[name](K, F)
    old.load_state_dict(state)
    old.eval()
    new = build_model(name, K, F).eval()
    new.load_state_dict(convert_legacy_state_dict(name, state, K))
    torch.manual_seed(0)
    z = torch.rand(1, 3, 40, 40)
    with torch.no_grad():
        if name == "unfolded_ScCP":
            old(z)
            old.alpha[-1] = 1 / torch.sqrt(1 + 2 * old.sigma[-1])
        torch.testing.assert_close(new(z), old(z), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "unfolded_ScCP"])
def test_last_iterate_is_output(name):
    torch.manual_seed(0)
    model = build_model(name, K=4, F=5)
    z = torch.rand(1, 3, 12, 12)
    with torch.no_grad():
        its = model.iterates(z)
        assert len(its) == 4
        torch.testing.assert_close(its[-1], model(z))
