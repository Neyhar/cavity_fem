"""Experiment: cavity, sigma = 0.

Without conductivity the coercivity argument fails, and the discrete matrix
C - omega^2 M is singular exactly when omega^2 is an eigenvalue of the
generalized problem C c = lambda M c. This script shows three things on the
unit cube with mu = eps = 1:

1. Discrete resonances. The nonzero eigenvalues of C c = lambda M c approximate
   the cavity eigenvalues pi^2 (a^2 + b^2 + c^2), with at least two of a, b, c
   nonzero. The lowest is 2 pi^2 (omega = pi sqrt 2) with multiplicity 3.
2. Loss of invertibility. The smallest singular value of C - omega^2 M,
   computed as the smallest |eigenvalue| of this Hermitian matrix, drops to
   zero at a discrete resonance when sigma = 0, and stays bounded away from
   zero when sigma > 0.
3. Blow-up and the solvability condition. With J_e = e_z, ||E_h|| grows like
   1/|omega - omega_res| near omega = pi sqrt 2 when sigma = 0. At the
   resonance pi sqrt 3 nothing happens, because e_z is orthogonal to that mode.

Run `python sigma_zero.py --help` for options.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, spsolve

from cavity_fem import geometry, local_matrices, mesh, quadrature, basis_at, topology


def global_matrices(m):
    """Curl matrix C, mass matrix M and load for J_e = e_z on the unit cube."""
    xyz, tets = mesh("cube", m)
    edges, cell_edges, free = topology(tets)
    v, grad, vol = geometry(xyz, tets)
    Cl, Ml, _ = local_matrices(grad, vol)
    n = len(edges)
    rows = np.repeat(cell_edges, 6, 1).ravel()
    cols = np.tile(cell_edges, (1, 6)).ravel()
    C = coo_matrix((Cl.ravel(), (rows, cols)), shape=(n, n)).tocsr()[free][:, free]
    M = coo_matrix((Ml.ravel(), (rows, cols)), shape=(n, n)).tocsr()[free][:, free]
    # f_i = int e_z . phi_i dx (the load is i*omega*f)
    lam, w = quadrature(2)
    phi = basis_at(lam, grad)                                   # (K,Q,6,3)
    wts = 6 * vol[:, None] * w[None]
    f = np.zeros(n)
    np.add.at(f, cell_edges, np.einsum("kq,kqi->ki", wts, phi[..., 2]))
    return C, M, f[free]


def exact_eigenvalues(count):
    """Cavity eigenvalues pi^2 (a^2+b^2+c^2) of the unit cube, with multiplicity."""
    vals = []
    for a in range(6):
        for b in range(6):
            for c in range(6):
                nonzero = (a > 0) + (b > 0) + (c > 0)
                if nonzero >= 2:
                    # two independent polarizations if all indices are nonzero
                    vals += [np.pi**2 * (a*a + b*b + c*c)] * (2 if nonzero == 3 else 1)
    return np.sort(vals)[:count]


SHIFT = 25.0   # between 2pi^2 and 3pi^2: the five nearest eigenvalues are the
               # modes at 2pi^2 (x3) and 3pi^2 (x2); the gradient kernel (eigenvalue
               # 0) and the next mode (5pi^2) are both farther away.
COUNT = 5


def resonances(C, M, vectors=False):
    """The five lowest nonzero eigenvalues of C c = lambda M c."""
    out = eigsh(C.tocsc(), k=COUNT, M=M.tocsc(), sigma=SHIFT, which="LM",
                return_eigenvectors=vectors)
    if vectors:
        order = np.argsort(out[0])
        return out[0][order], out[1][:, order]
    return np.sort(out)


def smallest_abs_eig(C, M, omega):
    """Smallest |eigenvalue| of the real symmetric matrix C - omega^2 M, which is
    its smallest singular value."""
    A = (C - omega**2 * M).tocsc()
    return float(abs(eigsh(A, k=1, sigma=0.0, which="LM", return_eigenvectors=False)[0]))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16])
    p.add_argument("--m", type=int, default=8, help="mesh for the sweep")
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    out = {}

    # 1. discrete resonances converge to the exact ones
    exact = exact_eigenvalues(COUNT)
    print("exact omega^2:", np.round(exact, 3))
    out["exact"] = exact.tolist()
    out["discrete"] = {}
    for m in a.levels:
        C, M, _ = global_matrices(m)
        lam = resonances(C, M)
        err = np.abs(lam - exact[:len(lam)]) / exact[:len(lam)]
        out["discrete"][m] = dict(eigs=lam.tolist(), max_rel_err=float(err.max()))
        print(f"m={m:3d}  discrete omega^2: {np.round(lam, 3)}  "
              f"max rel. error: {err.max():.2e}")

    # 2-3. sweep through the first resonances on one mesh
    C, M, f = global_matrices(a.m)
    vals, vecs = resonances(C, M, vectors=True)
    w_res = np.sqrt(vals[0])
    out["sweep_mesh"] = a.m
    out["omega_res"] = float(w_res)
    print(f"\nm={a.m}: first discrete resonance omega = {w_res:.5f} "
          f"(exact pi*sqrt2 = {np.pi*np.sqrt(2):.5f})")

    # distance to resonance vs size of the solution, sigma = 0
    rows = []
    for d in [1e-1, 1e-2, 1e-3, 1e-4]:
        om = w_res + d
        c = spsolve((C - om**2 * M).tocsc(), 1j * om * f)
        norm = float(np.sqrt(abs(np.vdot(c, M @ c))))
        smin = smallest_abs_eig(C, M, om)
        rows.append(dict(delta=d, norm=norm, smin=smin))
        print(f"sigma=0  omega = res + {d:.0e}:  ||E_h|| = {norm:10.3e}   "
              f"smallest |eig| = {smin:.3e}   ||E_h||*delta = {norm*d:.3f}")
    out["approach"] = rows

    # conductivity caps the response at the resonance itself
    caps = []
    for sigma in [0.05, 0.2, 1.0]:
        om = w_res
        A = (C - om**2 * (1 + 1j*sigma/om) * M).tocsc()
        c = spsolve(A, 1j * om * f)
        norm = float(np.sqrt(abs(np.vdot(c, M @ c))))
        caps.append(dict(sigma=sigma, norm=norm))
        print(f"sigma={sigma:<4}  omega = res exactly:  ||E_h|| = {norm:.3e}")
    out["with_conductivity"] = caps

    # solvability: the mode at pi*sqrt3 is orthogonal to e_z
    near3 = np.abs(vals - 3*np.pi**2) < 0.1 * np.pi**2
    near2 = np.abs(vals - 2*np.pi**2) < 0.1 * np.pi**2
    # load f is real; overlap with each mode (modes are M-orthonormal)
    ov2 = float(np.linalg.norm(vecs[:, near2].T @ f))
    ov3 = float(np.linalg.norm(vecs[:, near3].T @ f))
    out["overlap"] = dict(mode_2pi2=ov2, mode_3pi2=ov3)
    print(f"\noverlap of e_z with the modes at 2pi^2: {ov2:.3e}, at 3pi^2: {ov3:.3e}")

    (a.out / "sigma_zero.json").write_text(json.dumps(out, indent=2, default=float))
    print("wrote", a.out / "sigma_zero.json")


if __name__ == "__main__":
    main()
