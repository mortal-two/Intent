"""Execute observable IntentDSL updates and check their exact effects."""

import os
import shutil

import pytest


def device_for(backend):
    torch = pytest.importorskip("torch")
    if backend == "mojo":
        if not (os.environ.get("INTENT_MOJO") or shutil.which("mojo")):
            pytest.skip("requires Mojo compiler")
        return torch, "cpu"
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA device")
    pytest.importorskip("cuda.tile" if backend == "cutile" else "triton")
    return torch, "cuda"


@pytest.mark.parametrize("backend", ["triton", "cutile", "mojo"])
def test_guarded_gather_and_inout_write(backend):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def update(
        source: I.In[I.f64, ("S",)],
        indices: I.In[I.i64, ("M", "N")],
        enabled: I.In[I.bool_, ("M", "N")],
        small: I.In[I.i16, ("M", "N")],
        out: I.InOut[I.f64, ("M", "N")],
        bits: I.Out[I.i64, ("M", "N")],
        copied: I.Out[I.i16, ("M", "N")],
    ):
        for row in I.parallel(out.dim(0)):
            for col in I.parallel(out.dim(1)):
                key = I.cast(indices[row, col], I.index)
                if enabled[row, col]:
                    out[row, col] = I.gather(
                        source, key, valid=key >= 0, fill=I.cast(-1.0, I.f64)
                    )
                bits[row, col] = I.bitcast(out[row, col], I.i64)
                copied[row, col] = small[row, col]

    source = torch.tensor([1.0 + 2**-45, 0, 2.0 + 2**-45, 0, 3.0],
                          dtype=torch.float64, device=device)[::2]
    indices = torch.tensor([[1, -4, 2**35, 0]], dtype=torch.int64, device=device)
    enabled = torch.tensor([[True, True, False, True]], device=device)
    small = torch.tensor([[-32768, -1, 0, 32767]], dtype=torch.int16, device=device)
    out = torch.full_like(indices, 99.0, dtype=torch.float64)
    bits, copied = torch.empty_like(indices), torch.empty_like(small)

    I.jit(update, backend=backend, library=resolve_compiler_library())(
        source, indices, enabled, small, out, bits, copied
    )
    expected = torch.tensor([[2.0 + 2**-45, -1.0, 99.0, 1.0 + 2**-45]],
                            dtype=torch.float64, device=device)
    assert torch.equal(out, expected)
    assert torch.equal(bits, expected.view(torch.int64))
    assert torch.equal(copied, small)


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_indexed_atomics_keep_old_values_and_preserve_tail(backend):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def update(
        keys: I.In[I.i32, ("M", "N")],
        x: I.InOut[I.i32, ("K",)],
        y: I.InOut[I.i32, ("K",)],
        z: I.InOut[I.i32, ("K",)],
        old_x: I.Out[I.i32, ("M", "N")],
        old_y: I.Out[I.i32, ("M", "N")],
    ):
        for row in I.parallel(keys.dim(0)):
            key = keys[row, :]
            old_x[row, :] = I.atomic_exchange(x, key, I.cast(7, I.i32),
                                              order="relaxed", in_bounds=True)
            old_y[row, :] = I.atomic_cas(y, key, I.cast(4, I.i32), I.cast(9, I.i32),
                                         order="relaxed", in_bounds=True)
            I.atomic_exchange(z, key, I.cast(11, I.i32), order="relaxed", in_bounds=True)

    def array(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    keys = array([[1, 2, 1]]).repeat(37, 1)
    x = array([-1, 8, -1, 3, -1, 1, -1, 5])
    y = array([-1, 4, -1, 4, -1, 2, -1, 5])
    z = x.clone()
    old_x, old_y = torch.empty_like(keys), torch.empty_like(keys)
    I.jit(update, backend=backend, library=resolve_compiler_library())(
        keys, x[1::2], y[1::2], z[1::2], old_x, old_y
    )

    assert x.tolist() == [-1, 8, -1, 7, -1, 7, -1, 5]
    assert y.tolist() == [-1, 4, -1, 9, -1, 2, -1, 5]
    assert z.tolist() == [-1, 8, -1, 11, -1, 11, -1, 5]
    assert sorted(old_x[keys == 1].tolist()) == [3] + [7] * 73
    assert sorted(old_x[keys == 2].tolist()) == [1] + [7] * 36
    assert sorted(old_y[keys == 1].tolist()) == [4] + [9] * 73
    assert old_y[keys == 2].tolist() == [2] * 37


@pytest.mark.parametrize("backend", ["triton", "cutile"])
def test_atomic_update_retries_and_returns_previous_values(backend):
    from conftest import resolve_compiler_library
    import intentdsl as I

    torch, device = device_for(backend)

    @I.kernel
    def update(
        keys: I.In[I.i32, ("M", "N")],
        up: I.InOut[I.i32, ("K",)],
        down: I.InOut[I.i32, ("K",)],
        prior_up: I.Out[I.i32, ("M", "N")],
        prior_down: I.Out[I.i32, ("M", "N")],
    ):
        for row in I.parallel(keys.dim(0)):
            key = keys[row, :]
            prior_up[row, :] = I.atomic_update(
                up, key,
                lambda old: I.cast(0, I.i32)
                if (old ^ I.cast(-2147483648, I.i32)) >= I.cast(-2147483631, I.i32)
                else old + I.cast(1, I.i32),
                order="relaxed", in_bounds=True,
            )
            prior_down[row, :] = I.atomic_update(
                down, key,
                lambda old: I.cast(137, I.i32)
                if old == I.cast(0, I.i32)
                else I.cast(137, I.i32)
                if (old ^ I.cast(-2147483648, I.i32)) > I.cast(-2147483511, I.i32)
                else old - I.cast(1, I.i32),
                order="relaxed", in_bounds=True,
            )

    def tensor(data):
        return torch.tensor(data, dtype=torch.int32, device=device)

    # Many logical updates collide across tiles. Only the multiset of old
    # values per address is deterministic. Odd storage indices are sentinels.
    keys = tensor([[2, 0, 2, 1, 0, 1, 2]]).repeat(37, 1)
    initial = [-1, 17, 0, 777]
    up = tensor([v for value in initial for v in (value, -99)])
    down = up.clone()
    old_up, old_down = torch.empty_like(keys), torch.empty_like(keys)
    I.jit(update, backend=backend, library=resolve_compiler_library())(
        keys, up[::2], down[::2], old_up, old_down
    )

    for buffer, old, rule in (
        (up, old_up, lambda value: 0 if value >= 17 else value + 1),
        (down, old_down, lambda value: 137 if value == 0 or value > 137 else value - 1),
    ):
        expected = initial.copy()
        for key, initial_value in enumerate(initial):
            observed = old[keys == key].tolist()
            prior = initial_value
            previous = []
            for _ in range(len(observed)):
                previous.append(prior)
                prior = rule(prior & 0xffffffff)
            assert sorted(observed) == sorted(previous)
            expected[key] = prior
        assert buffer[::2].tolist() == expected
        assert buffer[1::2].tolist() == [-99] * len(initial)
