"""Capture and execute the FP32 elementary math operations."""

import os
import shutil

import pytest


def device_for(backend):
    torch = pytest.importorskip("torch")
    if backend == "mojo":
        if not (os.environ.get("INTENT_MOJO") or shutil.which("mojo")):
            pytest.skip("requires Mojo compiler")
        device = "cpu"
    else:
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA device")
        pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
        device = "cuda"
    return torch, device


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
@pytest.mark.parametrize("form", ["row", "scalar", "ordered_row"])
def test_unary_math(backend, form):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def row(
        x: I.In[I.f32, ("M", "N")],
        y: I.In[I.f32, ("M", "N")],
        s: I.Out[I.f32, ("M", "N")],
        c: I.Out[I.f32, ("M", "N")],
        l: I.Out[I.f32, ("M", "N")],
        e: I.Out[I.f32, ("M", "N")],
        t: I.Out[I.f32, ("M", "N")],
        p: I.Out[I.f32, ("M", "N")],
    ):
        for m in I.parallel(x.dim(0)):
            v = x[m, :]
            s[m, :] = I.sin(v)
            c[m, :] = I.cos(v)
            l[m, :] = I.log2(v)
            e[m, :] = I.exp2(v)
            t[m, :] = I.tanh(v)
            p[m, :] = I.pow(v, y[m, :])

    @I.kernel
    def scalar(
        x: I.In[I.f32, ("M", "N")],
        y: I.In[I.f32, ("M", "N")],
        s: I.Out[I.f32, ("M", "N")],
        c: I.Out[I.f32, ("M", "N")],
        l: I.Out[I.f32, ("M", "N")],
        e: I.Out[I.f32, ("M", "N")],
        t: I.Out[I.f32, ("M", "N")],
        p: I.Out[I.f32, ("M", "N")],
    ):
        for m in I.parallel(x.dim(0)):
            for n in I.parallel(x.dim(1)):
                v = x[m, n]
                s[m, n] = I.sin(v)
                c[m, n] = I.cos(v)
                l[m, n] = I.log2(v)
                e[m, n] = I.exp2(v)
                t[m, n] = I.tanh(v)
                p[m, n] = I.pow(v, y[m, n])

    @I.kernel
    def ordered_row(
        x: I.In[I.f32, ("B", "M", "N")],
        y: I.In[I.f32, ("B", "M", "N")],
        s: I.Out[I.f32, ("B", "M", "N")],
        c: I.Out[I.f32, ("B", "M", "N")],
        l: I.Out[I.f32, ("B", "M", "N")],
        e: I.Out[I.f32, ("B", "M", "N")],
        t: I.Out[I.f32, ("B", "M", "N")],
        p: I.Out[I.f32, ("B", "M", "N")],
    ):
        for b in I.parallel(x.dim(0)):
            for m in I.parallel(x.dim(1)):
                v = x[b, m, :]
                s[b, m, :] = I.sin(v)
                c[b, m, :] = I.cos(v)
                l[b, m, :] = I.log2(v)
                e[b, m, :] = I.exp2(v)
                t[b, m, :] = I.tanh(v)
                p[b, m, :] = I.pow(v, y[b, m, :])

    x = torch.tensor(
        [-1e20, -149.0, -2.5, -1.0, -0.0, 0.0, 2.0**-149, 0.25, 0.5,
         1.0, 2.0, 8.0, 128.0, 1e20, float("-inf"), float("inf"), float("nan")],
        dtype=torch.float32,
        device=device,
    ).repeat(3, 5)
    y = torch.tensor(
        [2, 2, 0.5, -3, -3, 0, 0.5, 0.25, -2, float("nan"), -2.5, 2, 0.5,
         2, -3, 0.5, 0],
        dtype=torch.float32,
        device=device,
    ).repeat(3, 5)
    if form == "ordered_row":
        x = x.repeat(2, 1, 1)
        y = y.repeat(2, 1, 1)
    outputs = tuple(torch.full_like(x, 12345.0) for _ in range(6))
    definition = {"row": row, "scalar": scalar, "ordered_row": ordered_row}[form]
    call = I.jit(definition, backend=backend, library=resolve_compiler_library())
    root = call.compiler.root_ir(definition.source).decode()
    dialect = "kir" if form == "row" else "math"
    for op in ("sin", "cos", "log2", "exp2", "tanh", "pow" if form == "row" else "powf"):
        assert f"{dialect}.{op}" in root

    call(x, y, *outputs)
    x64, y64 = x.cpu().double(), y.cpu().double()
    references = {
        "sin": torch.sin(x64),
        "cos": torch.cos(x64),
        "log2": torch.log2(x64),
        "exp2": torch.exp2(x64),
        "tanh": torch.tanh(x64),
        "pow": torch.pow(x64, y64),
    }
    for actual, (op, expected) in zip(outputs, references.items()):
        torch.testing.assert_close(
            actual.cpu(), expected.float(), rtol=1e-6, atol=1e-7, equal_nan=True,
            msg=lambda message: f"{op}: {message}",
        )
    assert torch.equal(torch.signbit(outputs[0][x == 0]), torch.signbit(x[x == 0]))


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
def test_classify_special_values(backend):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def classify(
        x: I.In[I.f32, ("M", "N")],
        nan: I.Out[I.bool_, ("M", "N")],
        finite: I.Out[I.bool_, ("M", "N")],
        logarithm: I.Out[I.f32, ("M", "N")],
    ):
        for row in I.parallel(x.dim(0)):
            values = x[row, :]
            nan[row, :] = I.isnan(values)
            finite[row, :] = I.isfinite(values)
            logarithm[row, :] = I.log(values)

    x = torch.tensor([[0.0, -0.0, 1.0, 2.0, float("inf"), float("-inf"),
                       float("nan"), 2**-149]], dtype=torch.float32, device=device)
    nan, finite = (torch.empty_like(x, dtype=torch.bool) for _ in range(2))
    logarithm = torch.empty_like(x)
    I.jit(classify, backend=backend, library=resolve_compiler_library())(
        x, nan, finite, logarithm
    )
    assert torch.equal(nan, torch.isnan(x))
    assert torch.equal(finite, torch.isfinite(x))
    torch.testing.assert_close(logarithm.cpu(), x.cpu().double().log().float(),
                               equal_nan=True)


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
def test_fma_requires_single_rounding(backend):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def fused(
        a: I.In[I.f32, ("M", "N")],
        b: I.In[I.f32, ("M", "N")],
        c: I.In[I.f32, ("M", "N")],
        out: I.Out[I.f32, ("M", "N")],
    ):
        for row in I.parallel(a.dim(0)):
            out[row, :] = I.fma(a[row, :], b[row, :], c[row, :])

    a = torch.full((2, 17), 1 + 2**-23, device=device)
    b = torch.full_like(a, 1 - 2**-23)
    c = torch.full_like(a, -1)
    out = torch.empty_like(a)
    call = I.jit(fused, backend=backend, library=resolve_compiler_library())
    if backend == "cutile":
        with pytest.raises(ValueError, match="lacks an explicit fused multiply-add API"):
            call(a, b, c, out)
    else:
        call(a, b, c, out)
        assert torch.equal(out, torch.full_like(out, -2**-46))
