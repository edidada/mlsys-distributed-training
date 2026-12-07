import numpy as np
import pytest
from mpi4py import MPI
from model.zero_dp_stage3 import ZeroDPStage3FCLayer, ZeroDPAdam
from model.func_impl import naive_collect_forward_input, naive_collect_backward_x, collect_weight_grad
from data.data_parallel_preprocess import split_data

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()

@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dims', [(3, 5), (1, 1)])
def test_zero_random_dense_adam_oracle(dtype, dims):
    n, m = dims
    rng = np.random.default_rng(340)
    w = rng.normal(size=(n, m)).astype(dtype)
    b = rng.normal(size=(1, m)).astype(dtype)
    layer = ZeroDPStage3FCLayer(comm, n, m, size, w, b)
    opt = ZeroDPAdam([layer], lr=0.003)
    mw, vw, mb, vb = [np.zeros_like(p) for p in (w, w, b, b)]
    grad_w_identity, grad_b_identity = layer.grad_w_shard, layer.grad_b_shard
    for step in range(1, 4):
        xs = [np.random.default_rng(500 + step * 10 + r).normal(size=(2, n)).astype(dtype) for r in range(size)]
        gs = [np.random.default_rng(900 + step * 10 + r).normal(size=(2, m)).astype(dtype) for r in range(size)]
        np.testing.assert_allclose(layer.forward(xs[rank]), xs[rank] @ w + b, atol=2e-6, rtol=2e-5)
        gx = layer.backward(gs[rank])[0]
        assert layer.grad_w_shard is grad_w_identity
        assert layer.grad_b_shard is grad_b_identity
        np.testing.assert_allclose(gx, gs[rank] @ w.T, atol=2e-6, rtol=2e-5)
        gw = sum(x.T @ g for x, g in zip(xs, gs))
        gb = sum(g.sum(axis=0, keepdims=True) for g in gs)
        mw = .9 * mw + .1 * gw
        vw = .999 * vw + .001 * gw**2
        mb = .9 * mb + .1 * gb
        vb = .999 * vb + .001 * gb**2
        w -= .003 * (mw / (1 - .9**step)) / (np.sqrt(vw / (1 - .999**step)) + 1e-8)
        b -= .003 * (mb / (1 - .9**step)) / (np.sqrt(vb / (1 - .999**step)) + 1e-8)
        opt.step()
        for shard, full in ((layer.w_shard, w), (layer.b_shard, b)):
            gathered = np.empty(shard.size * size, dtype=dtype)
            comm.Allgather(shard, gathered)
            np.testing.assert_allclose(gathered[:full.size].reshape(full.shape), full, atol=2e-6, rtol=2e-5)
            np.testing.assert_array_equal(gathered[full.size:], 0)
        for (_, name), state in opt.state.items():
            shard = layer.w_shard if name == 'w' else layer.b_shard
            assert state['m'].shape == shard.shape == state['v'].shape

@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_noncontiguous_collectives(dtype):
    x = (np.arange(24).reshape(3, 8) + rank * 30).astype(dtype)[:, ::2]
    got = naive_collect_forward_input(x, comm, size)
    np.testing.assert_array_equal(got, np.concatenate([x + (r-rank)*30 for r in range(size)], axis=1))
    g = (np.arange(3 * size * 4).reshape(3, size * 4) + rank * 7).astype(dtype)
    expected = sum(g + (r-rank)*7 for r in range(size))[:, rank*4:(rank+1)*4]
    np.testing.assert_allclose(naive_collect_backward_x(g, comm, size), expected)
    gw, gb = collect_weight_grad(x, x[:1], comm)
    np.testing.assert_allclose(gw, x + ((size-1)/2-rank)*30)
    np.testing.assert_allclose(gb, x[:1] + ((size-1)/2-rank)*30)


def test_uneven_data_retains_samples():
    x, y = np.arange(22).reshape(11, 2), np.arange(11)
    chunks = [split_data(x, y, 2, 3, r*2) for r in range(3)]
    np.testing.assert_array_equal(np.concatenate([c[0] for c in chunks]), x)
    np.testing.assert_array_equal(np.concatenate([c[1] for c in chunks]), y)
    for r in range(3):
        np.testing.assert_array_equal(split_data(x, y, 2, 3, r*2+1)[0], chunks[r][0])
