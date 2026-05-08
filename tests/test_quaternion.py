import torch

from quadrotor.quaternion import quat_mul, quat_conj, sandwich


def test_quat_mul_identity():
    """1 * q == q for any q (identity quaternion is (1, 0, 0, 0))."""
    one = torch.tensor([1.0, 0.0, 0.0, 0.0])
    q = torch.tensor([0.5, 0.5, 0.5, 0.5])
    assert torch.allclose(quat_mul(one, q), q)
    assert torch.allclose(quat_mul(q, one), q)


def test_quat_mul_basis():
    """i * j == k (Hamilton's product)."""
    i = torch.tensor([0.0, 1.0, 0.0, 0.0])
    j = torch.tensor([0.0, 0.0, 1.0, 0.0])
    k = torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert torch.allclose(quat_mul(i, j), k)


def test_quat_conj():
    q = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected = torch.tensor([1.0, -2.0, -3.0, -4.0])
    assert torch.allclose(quat_conj(q), expected)


def test_sandwich_norm_preserving():
    """|q_L · v · q̄_R| == |v| for unit quaternions q_L, q_R."""
    torch.manual_seed(0)
    q_L = torch.randn(4); q_L = q_L / q_L.norm()
    q_R = torch.randn(4); q_R = q_R / q_R.norm()
    v = torch.randn(4)
    out = sandwich(q_L, v, q_R)
    assert torch.allclose(out.norm(), v.norm(), atol=1e-5)


def test_sandwich_inverse():
    """T_inv(T(v)) == v for the sandwich transform.

    Forward: T(v)   = q_L · v · q̄_R
    Inverse: T⁻¹(v) = q̄_L · v · q_R   (note the q_R, NOT q̄_R)
    To express the inverse via `sandwich(...)`, we pass the already-
    conjugated q_L on the left and use `_right_conj=False` so q_R is
    applied as-is on the right.
    """
    torch.manual_seed(1)
    q_L = torch.randn(4); q_L = q_L / q_L.norm()
    q_R = torch.randn(4); q_R = q_R / q_R.norm()
    v = torch.randn(4)
    fwd = sandwich(q_L, v, q_R)
    inv = sandwich(quat_conj(q_L), fwd, q_R, _right_conj=False)
    assert torch.allclose(inv, v, atol=1e-5)


def test_batched_sandwich():
    """sandwich works on a batch (N, 4) of vectors with one (q_L, q_R) pair."""
    torch.manual_seed(2)
    q_L = torch.randn(4); q_L = q_L / q_L.norm()
    q_R = torch.randn(4); q_R = q_R / q_R.norm()
    V = torch.randn(8, 4)
    out = sandwich(q_L, V, q_R)
    assert out.shape == (8, 4)
    assert torch.allclose(out.norm(dim=-1), V.norm(dim=-1), atol=1e-5)
