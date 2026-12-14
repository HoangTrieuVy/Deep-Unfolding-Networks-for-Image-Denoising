import pytest
import torch

from unfolded_denoising.lipschitz import layer_maps, layer_norms, lipschitz_bound, operator_norm
from unfolded_denoising.models import build_model

UNFOLDED = ["unfolded_ISTA", "unfolded_FISTA", "unfolded_CP", "unfolded_ScCP"]


def test_operator_norm_matches_svd():
    torch.manual_seed(0)
    A = torch.randn(7, 5, dtype=torch.float64)
    norm = operator_norm(lambda v: (A @ v,), [torch.zeros(5, dtype=torch.float64)])
    assert norm == pytest.approx(torch.linalg.matrix_norm(A, ord=2).item(), rel=1e-5)


@pytest.mark.parametrize("name", UNFOLDED)
def test_layers_compose_to_forward(name):
    torch.manual_seed(0)
    model = build_model(name, K=4, F=5).double()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if not n.startswith("D"):
                p.uniform_(0.3, 1.2)
    z = torch.rand(1, 3, 9, 9, dtype=torch.float64)
    layers = layer_maps(model)
    s = ()
    for f in layers[:-1]:
        pre = f(z, s)
        # activation: identity on the first component, hardtanh on the second
        s = (pre[0], torch.nn.functional.hardtanh(pre[1]))
    out = layers[-1](z, s)[0]
    torch.testing.assert_close(out, model(z))


@pytest.mark.parametrize("name", UNFOLDED)
def test_input_bound_is_a_valid_lipschitz_bound(name):
    torch.manual_seed(0)
    model = build_model(name, K=3, F=4).double()
    shape = (1, 3, 8, 8)
    chi = lipschitz_bound(model, image_shape=shape, definition="input")
    with torch.no_grad():
        for _ in range(20):
            z, e = torch.rand(shape, dtype=torch.float64), 1e-3 * torch.randn(shape, dtype=torch.float64)
            ratio = (model(z + e) - model(z)).norm() / e.norm()
            assert ratio <= chi * (1 + 1e-6)


def test_layer_norm_matches_dense_jacobian():
    torch.manual_seed(0)
    model = build_model("unfolded_FISTA", K=3, F=2).double()
    shape = (1, 3, 4, 4)
    norms = layer_norms(model, image_shape=shape, definition="paper")
    # dense check of the middle layer: (u_prev, u) -> (u, step)
    f = layer_maps(model)[1]
    u = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
    def lin(v):
        a, b = v[:32].view_as(u), v[32:].view_as(u)
        out = f(torch.zeros(shape, dtype=torch.float64), (a, b))
        return torch.cat([t.flatten() for t in out])
    J = torch.autograd.functional.jacobian(lin, torch.zeros(64, dtype=torch.float64))
    assert norms[1] == pytest.approx(torch.linalg.matrix_norm(J, ord=2).item(), rel=1e-4)
