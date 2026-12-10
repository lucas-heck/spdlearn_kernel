"""SPD Learn multi-model parity and multi-step CUDA graph replay checks."""

from __future__ import annotations

import copy

import pytest
import spd_learn.models as sm
import torch

import spdlearn_kernel as K

pytestmark = pytest.mark.cuda


def _build_test_model(name: str):
    if name == "SPDNet":
        return sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3), (4, 6, 64)
    if name == "SPDNet_fused":
        return (
            sm.SPDNet(input_type="raw", n_chans=6, subspacedim=4, n_outputs=3, fused_spectral=True),
            (4, 6, 64),
        )
    if name == "EEGSPDNet":
        return sm.EEGSPDNet(
            n_chans=6, n_outputs=3, n_filters=2, bimap_sizes=(2, 2), filter_time_length=5
        ), (4, 6, 64)
    if name == "PhaseSPDNet":
        return sm.PhaseSPDNet(n_chans=4, n_outputs=3, order=2, lag=1, subspacedim=5), (4, 4, 64)
    if name == "MAtt":
        return sm.MAtt(
            n_chans=6,
            n_outputs=3,
            n_patches=2,
            temporal_out_channels=6,
            attention_in_features=6,
            attention_out_features=4,
        ), (4, 6, 64)
    if name == "SPDTransNet":
        return sm.SPDTransNet(n_chans=6, n_outputs=3, dropout=0.0), (4, 6, 64)
    if name == "CorNet":
        return sm.CorNet(n_chans=6, n_outputs=3), (4, 6, 64)
    if name == "TSMNet":
        return sm.TSMNet(n_chans=6, n_outputs=3), (4, 6, 64)
    if name == "Green":
        return sm.Green(n_chans=6, n_outputs=3, sfreq=64, dropout=0.0), (4, 6, 64)
    raise ValueError(name)


@pytest.mark.parametrize(
    "model_name",
    [
        "SPDNet",
        "SPDNet_fused",
        pytest.param("EEGSPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("PhaseSPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("MAtt", marks=pytest.mark.model_compatibility),
        pytest.param("SPDTransNet", marks=pytest.mark.model_compatibility),
    ],
)
def test_models_outputs_gradients_and_cuda_graph(model_name, capture_graph, sync_free):
    torch.manual_seed(42)
    ref, shape = _build_test_model(model_name)
    ref = ref.cuda().double().eval()
    patched = K.patch_model(copy.deepcopy(ref))
    assert patched.state_dict().keys() == ref.state_dict().keys()

    g = torch.Generator(device="cpu").manual_seed(7)
    x0 = torch.randn(*shape, generator=g, dtype=torch.float64).cuda()
    y = torch.randint(0, 3, (shape[0],), generator=g).cuda()

    x_ref = x0.clone().requires_grad_(True)
    ref.zero_grad()
    out_ref = ref(x_ref)
    torch.nn.functional.cross_entropy(out_ref, y).backward()

    with K.use_backend():
        x_k = x0.clone().requires_grad_(True)
        patched.zero_grad()
        out_k = patched(x_k)
        torch.nn.functional.cross_entropy(out_k, y).backward()

    torch.testing.assert_close(out_k, out_ref, rtol=1e-8, atol=1e-8)
    torch.testing.assert_close(x_k.grad, x_ref.grad, rtol=1e-7, atol=1e-8)
    for (pname, p_ref), (_, p_k) in zip(ref.named_parameters(), patched.named_parameters()):
        torch.testing.assert_close(
            p_k.grad, p_ref.grad, rtol=1e-7, atol=1e-8, msg=f"{model_name}.{pname}"
        )

    # Verify zero host synchronization and full training-step CUDA graph capture in float32.
    torch.manual_seed(42)
    m32, _ = _build_test_model(model_name)
    m32 = K.patch_model(m32.cuda().float(), force_cusolver_lu=True)
    x32 = x0.float().clone()
    y32 = y.clone()
    opt = torch.optim.AdamW(
        m32.parameters(),
        lr=torch.tensor(1e-3, device="cuda"),
        weight_decay=1e-3,
        capturable=True,
        foreach=True,
        fused=False,
    )

    def step_body():
        opt.zero_grad(set_to_none=False)
        loss = torch.nn.functional.cross_entropy(m32(x32), y32)
        loss.backward()
        opt.step()
        return loss.detach()

    with K.use_backend():
        graph, loss_buf = capture_graph(step_body)
        with sync_free():
            graph.replay()
        assert torch.isfinite(loss_buf)


@pytest.mark.parametrize(
    "model_name",
    [
        "TSMNet",
        pytest.param("SPDNet", marks=pytest.mark.model_compatibility),
        pytest.param("CorNet", marks=pytest.mark.model_compatibility),
        pytest.param("Green", marks=pytest.mark.model_compatibility),
    ],
)
def test_multistep_graph_replay_matches_eager_state_and_buffers(model_name):
    """Check that replay matches eager updates to parameters, optimizer state, and buffers."""
    torch.manual_seed(123)
    base, shape = _build_test_model(model_name)
    base = base.cuda().float().train()
    if model_name == "TSMNet":
        # Centering before covariance cancels both convolutional biases. Freeze these
        # biases in the fixture so AdamW does not amplify roundoff-only gradients.
        base.cnn[0].bias.requires_grad_(False)
        base.cnn[1].bias.requires_grad_(False)

    m_eager = K.patch_model(copy.deepcopy(base), force_cusolver_lu=True)
    m_graph = K.patch_model(copy.deepcopy(base), force_cusolver_lu=True)

    opt_kwargs = {
        "lr": torch.tensor(1e-3, device="cuda"),
        "weight_decay": 1e-3,
        "capturable": True,
        "foreach": True,
        "fused": False,
    }
    opt_eager = torch.optim.AdamW(m_eager.parameters(), **opt_kwargs)
    opt_graph = torch.optim.AdamW(m_graph.parameters(), **opt_kwargs)

    gen = torch.Generator(device="cpu").manual_seed(99)
    n_warmup = 3
    n_steps = 5
    batches = [
        (
            torch.randn(*shape, generator=gen, dtype=torch.float32).cuda(),
            torch.randint(0, 3, (shape[0],), generator=gen).cuda(),
        )
        for _ in range(n_warmup + n_steps)
    ]

    x_static = batches[0][0].clone()
    y_static = batches[0][1].clone()
    loss_static = torch.zeros((), device="cuda", dtype=torch.float32)

    def _run_step(model, opt, x, y, out_loss):
        opt.zero_grad(set_to_none=False)
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        out_loss.copy_(loss.detach())

    # Capture graph using the exact same warmup batches and capture batch as eager.
    with K.use_backend():
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for i in range(n_warmup):
                x_static.copy_(batches[i][0])
                y_static.copy_(batches[i][1])
                _run_step(m_graph, opt_graph, x_static, y_static, loss_static)
        torch.cuda.current_stream().wait_stream(side)

        # Match the exact same warmup steps in eager mode.
        eager_loss = torch.zeros((), device="cuda", dtype=torch.float32)
        for i in range(n_warmup):
            _run_step(m_eager, opt_eager, batches[i][0], batches[i][1], eager_loss)

        # Capture step on batch index n_warmup, and run the same step eagerly.
        x_static.copy_(batches[n_warmup][0])
        y_static.copy_(batches[n_warmup][1])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            _run_step(m_graph, opt_graph, x_static, y_static, loss_static)
        torch.cuda.current_stream().wait_stream(side)
        # Note: capture does NOT execute the body; now replay n_steps distinct batches.

        eager_losses = []
        graph_losses = []
        for i in range(n_warmup, n_warmup + n_steps):
            xb, yb = batches[i]
            _run_step(m_eager, opt_eager, xb, yb, eager_loss)
            eager_losses.append(eager_loss.item())

            x_static.copy_(xb)
            y_static.copy_(yb)
            graph.replay()
            torch.cuda.synchronize()
            graph_losses.append(loss_static.item())

    # Losses must match across all distinct replayed batches (and actually change).
    assert len(set(round(v, 6) for v in graph_losses)) > 1
    torch.testing.assert_close(
        torch.tensor(graph_losses), torch.tensor(eager_losses), rtol=1e-4, atol=1e-5
    )

    # Parameters must have moved from init and match eager.
    any_moved = False
    for (name, p0), (_, pe), (_, pg) in zip(
        base.named_parameters(), m_eager.named_parameters(), m_graph.named_parameters()
    ):
        if (pg - p0).abs().max().item() > 0:
            any_moved = True
        torch.testing.assert_close(
            pg, pe, rtol=1e-4, atol=1e-5, msg=lambda msg: f"{model_name}.param.{name}\n{msg}"
        )
    assert any_moved

    # Optimizer step counters and AdamW moments must advance identically for all updated params.
    updated_params = 0
    for pe, pg in zip(m_eager.parameters(), m_graph.parameters()):
        assert (pe in opt_eager.state) == (pg in opt_graph.state)
        if pe not in opt_eager.state:
            continue
        updated_params += 1
        se = opt_eager.state[pe]
        sg = opt_graph.state[pg]
        assert int(sg["step"].item()) == n_warmup + n_steps
        torch.testing.assert_close(sg["step"], se["step"])
        torch.testing.assert_close(sg["exp_avg"], se["exp_avg"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(sg["exp_avg_sq"], se["exp_avg_sq"], rtol=1e-4, atol=1e-5)
    assert updated_params > 0

    # Stateful buffers (e.g. BatchNorm / SPDBatchNorm running stats) must match.
    for (bname, be), (_, bg) in zip(m_eager.named_buffers(), m_graph.named_buffers()):
        torch.testing.assert_close(bg, be, rtol=1e-4, atol=1e-5, msg=f"{model_name}.buf.{bname}")
