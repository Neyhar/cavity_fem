"""Lowest-order edge (Nedelec) finite elements for the conducting cavity.

Solves the discrete cavity problem:

    find E_h in X_h with
    int mu^{-1} curl E_h . conj(curl v) - omega^2 eps_c E_h . conj(v) dx
        = i omega int J_e . conj(v) dx        for all v in X_h,

where eps_c = eps + i sigma / omega and X_h is the lowest-order edge space with
zero circulation on every boundary edge (the conducting-wall condition).

How the integrals are computed
------------------------------
* Curl matrix: curl(phi_ab) = 2 grad(lam_a) x grad(lam_b) is constant on a
  tetrahedron, so C^K = |K| (curl phi_i) . (curl phi_j) exactly.
* Mass matrix: exact, using int_K lam_a lam_b dx = |K| (1 + delta_ab) / 20.
* Load vector and error norms: tensor Gauss rule on the reference tetrahedron
  (Duffy map), since J_e and the exact field are not polynomials.

Run `python cavity_fem.py --help` for options. Requires NumPy, SciPy, Matplotlib.
"""
import argparse
import json
import time
from itertools import combinations, permutations, product
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

EDGE = np.array(list(combinations(range(4), 2)))   # local edges a<b
FACE = np.array(list(combinations(range(4), 3)))
REF_GRAD = np.vstack((-np.ones(3), np.eye(3)))     # grads of lam on reference tet
LAM_INT = (np.ones((4, 4)) + np.eye(4)) / 20.0      # int lam_a lam_b / |K|
CASES = ("cube", "box", "l-shape")


# --------------------------------------------------------------------- mesh
def mesh(case, m):
    """Cubes of side 1/m, each split into six tetrahedra about its diagonal."""
    counts = {"cube": (m, m, m), "box": (2*m, m, m), "l-shape": (2*m, 2*m, m)}
    offset = {"cube": (0, 0, 0), "box": (0, 0, 0), "l-shape": (-1, -1, 0)}[case]
    shape = counts[case]
    xyz = np.array(list(product(*(range(k+1) for k in shape)))) / m + offset
    eye = np.eye(3, dtype=int)
    paths = np.array([np.vstack((np.zeros(3, int), np.cumsum(eye[list(p)], 0)))
                      for p in permutations(range(3))])          # (6,4,3)
    bases = np.array(list(product(*(range(k) for k in shape))))
    if case == "l-shape":   # remove the quadrant [0,1]^2 x [0,1]
        bases = bases[~((bases[:, 0] >= m) & (bases[:, 1] >= m))]
    corners = bases[:, None, None, :] + paths[None]               # (B,6,4,3)
    ids = np.ravel_multi_index(corners.reshape(-1, 3).T, tuple(k+1 for k in shape))
    # Sorting vertex ids makes every local edge a->b point from the lower to the
    # higher global vertex, so local and global edge orientations always agree.
    return xyz, np.sort(ids.reshape(-1, 4), axis=1)


def topology(tets):
    """Global edges, cell->edge map, and interior (free) edges."""
    edges, inv = np.unique(tets[:, EDGE].reshape(-1, 2), axis=0, return_inverse=True)
    faces, counts = np.unique(tets[:, FACE].reshape(-1, 3), axis=0, return_counts=True)
    bface = faces[counts == 1]
    bedges = np.unique(np.sort(bface[:, [[0, 1], [0, 2], [1, 2]]].reshape(-1, 2), 1), axis=0)
    on_wall = np.zeros(len(edges), bool)
    on_wall[np.searchsorted(edges[:, 0] * (tets.max()+1) + edges[:, 1],
                            bedges[:, 0] * (tets.max()+1) + bedges[:, 1])] = True
    return edges, inv.reshape(-1, 6), np.flatnonzero(~on_wall)


def geometry(xyz, tets):
    v = xyz[tets]
    jac = np.transpose(v[:, 1:] - v[:, :1], (0, 2, 1))           # columns = edges
    grad = REF_GRAD @ np.linalg.inv(jac)                         # (K,4,3)
    vol = np.abs(np.linalg.det(jac)) / 6
    return v, grad, vol


def quadrature(order):
    """Gauss rule on the reference tetrahedron (weights sum to 1/6)."""
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x+1)/2, w/2
    a, b, c = np.meshgrid(x, x, x, indexing="ij")
    wa, wb, wc = np.meshgrid(w, w, w, indexing="ij")
    ref = np.stack((a, (1-a)*b, (1-a)*(1-b)*c), -1).reshape(-1, 3)
    return np.column_stack((1-ref.sum(1), ref)), (wa*wb*wc*(1-a)**2*(1-b)).ravel()


def local_matrices(grad, vol):
    """Exact 6x6 curl and mass matrices on every cell."""
    i, j = EDGE.T
    curls = 2*np.cross(grad[:, i], grad[:, j])                   # (K,6,3)
    C = vol[:, None, None] * np.einsum("kic,kjc->kij", curls, curls)
    GG = np.einsum("kac,kbc->kab", grad, grad)
    a, b = i[:, None], j[:, None]
    c, d = i[None, :], j[None, :]
    M = vol[:, None, None] * (LAM_INT[a, c]*GG[:, b, d] - LAM_INT[a, d]*GG[:, b, c]
                              - LAM_INT[b, c]*GG[:, a, d] + LAM_INT[b, d]*GG[:, a, c])
    return C, M, curls


def basis_at(lam, grad):
    i, j = EDGE.T
    return lam[None, :, i, None]*grad[:, None, j] - lam[None, :, j, None]*grad[:, None, i]


# ----------------------------------------------------------- exact solution
def exact(x, kx, ky):
    """E = (0,0, sin(kx x) sin(ky y)) and its curl."""
    sx, sy = np.sin(kx*x[..., 0]), np.sin(ky*x[..., 1])
    zero = np.zeros_like(sx)
    E = np.stack((zero, zero, sx*sy), -1)
    curl = np.stack((ky*sx*np.cos(ky*x[..., 1]), -kx*np.cos(kx*x[..., 0])*sy, zero), -1)
    return E, curl


# -------------------------------------------------------------------- solve
def assemble_and_solve(xyz, tets, omega, mu, eps, sigma, source, chunk=20000, qorder=4):
    """source(x) must return i*omega*J_e at points x of shape (...,3)."""
    edges, cell_edges, free = topology(tets)
    v, grad, vol = geometry(xyz, tets)
    C, M, curls = local_matrices(grad, vol)
    eps_c = eps + 1j*sigma/omega
    A = C/mu - omega**2*eps_c*M
    lam, w = quadrature(qorder)
    rhs = np.zeros(len(edges), complex)
    for s in range(0, len(tets), chunk):
        sl = slice(s, s+chunk)
        phi = basis_at(lam, grad[sl])                             # (k,Q,6,3)
        xq = np.einsum("qa,kac->kqc", lam, v[sl])
        wts = 6*vol[sl, None]*w[None]                             # (k,Q)
        np.add.at(rhs, cell_edges[sl], np.einsum("kq,kqic,kqc->ki", wts, phi, source(xq)))
    rows = np.repeat(cell_edges, 6, 1).ravel()
    cols = np.tile(cell_edges, (1, 6)).ravel()
    K = coo_matrix((A.ravel(), (rows, cols)), shape=(len(edges),)*2).tocsr()[free][:, free]
    coef = np.zeros(len(edges), complex)
    coef[free] = spsolve(K.tocsc(), rhs[free])
    res = np.linalg.norm(K @ coef[free] - rhs[free]) / np.linalg.norm(rhs[free])
    return dict(coef=coef, cell_edges=cell_edges, grad=grad, vol=vol, v=v,
                curls=curls, free=free, residual=res, M=M, C=C)


def errors(sol, kx, ky, chunk=20000, qorder=5):
    lam, w = quadrature(qorder)
    e2 = c2 = n2 = nc2 = 0.0
    c = sol["coef"]
    for s in range(0, len(sol["vol"]), chunk):
        sl = slice(s, s+chunk)
        ck = c[sol["cell_edges"][sl]]                             # (k,6)
        phi = basis_at(lam, sol["grad"][sl])
        xq = np.einsum("qa,kac->kqc", lam, sol["v"][sl])
        wts = 6*sol["vol"][sl, None]*w[None]
        E, curl = exact(xq, kx, ky)
        Eh = np.einsum("ki,kqic->kqc", ck, phi)
        curlh = np.einsum("ki,kic->kc", ck, sol["curls"][sl])[:, None]
        e2 += np.sum(wts*np.sum(abs(E-Eh)**2, -1))
        c2 += np.sum(wts*np.sum(abs(curl-curlh)**2, -1))
        n2 += np.sum(wts*np.sum(abs(E)**2, -1))
        nc2 += np.sum(wts*np.sum(abs(curl)**2, -1))
    return np.sqrt(e2), np.sqrt(c2), np.sqrt(n2), np.sqrt(nc2)


# ------------------------------------------------------------- experiments
def one_edge_check(omega=2.0, eps=1.0, sigma=1.0):
    """Unit cube, m=1: one interior edge. Compare with the hand computation."""
    xyz, tets = mesh("cube", 1)
    edges, cell_edges, free = topology(tets)
    assert len(free) == 1
    _, grad, vol = geometry(xyz, tets)
    C, M, _ = local_matrices(grad, vol)
    k = free[0]
    pick = cell_edges == k
    a_cc = sum(C[n][pick[n]][:, pick[n]].item() for n in range(6))
    a_mm = sum(M[n][pick[n]][:, pick[n]].item() for n in range(6))
    eps_c = eps + 1j*sigma/omega
    coef = (a_mm) / (a_cc - omega**2*eps_c*a_mm)   # load = int |phi|^2 = 1/5
    out = dict(curl_entry=a_cc, mass_entry=a_mm, coefficient=complex(coef))
    assert abs(a_cc - 4) < 1e-12 and abs(a_mm - 0.2) < 1e-12
    assert abs(coef - 1/(20 - omega**2*eps_c)) < 1e-12
    return out


def convergence(cases, levels, omega, mu, eps, sigma):
    rows = []
    eps_c = eps + 1j*sigma/omega
    for case in cases:
        kx, ky = (np.pi/2 if case == "box" else np.pi), np.pi
        src = lambda x: ((kx**2+ky**2)/mu - omega**2*eps_c)*exact(x, kx, ky)[0]
        prev = None
        for m in levels:
            t0 = time.time()
            xyz, tets = mesh(case, m)
            sol = assemble_and_solve(xyz, tets, omega, mu, eps, sigma, src)
            l2, cu, nE, nC = errors(sol, kx, ky)
            r = dict(case=case, m=m, h=np.sqrt(3)/m, cells=len(tets),
                     dofs=len(sol["free"]), field_pct=100*l2/nE,
                     curl_pct=100*cu/nC,
                     hcurl_pct=100*np.hypot(l2, cu)/np.hypot(nE, nC),
                     residual=sol["residual"], seconds=time.time()-t0)
            r["rate"] = None if prev is None else np.log2(prev["hcurl_pct"]/r["hcurl_pct"])
            rows.append(r); prev = r
            print(f"{case:8} m={m:3d} dofs={r['dofs']:7d}  field={r['field_pct']:6.2f}%  "
                  f"H(curl)={r['hcurl_pct']:6.2f}%  rate={r['rate'] or float('nan'):.3f}  "
                  f"res={r['residual']:.1e}  ({r['seconds']:.1f}s)", flush=True)
    return rows


def resonance_sweep(m, omegas, sigmas, mu=1.0, eps=1.0):
    """Fixed current J_e = e_z on the unit cube; record ||E_h||_{L2} vs omega.

    Mass and curl matrices do not depend on omega or sigma, so they are assembled
    once and the load i*omega*J_e is scaled by omega.
    """
    xyz, tets = mesh("cube", m)
    base = assemble_and_solve(xyz, tets, 1.0, mu, eps, 0.0,
                              lambda x: np.broadcast_to([0, 0, 1j], x.shape))
    free, ce = base["free"], base["cell_edges"]
    rows = np.repeat(ce, 6, 1).ravel(); cols = np.tile(ce, (1, 6)).ravel()
    n = int(ce.max()) + 1
    C = coo_matrix((base["C"].ravel(), (rows, cols)), shape=(n, n)).tocsr()[free][:, free]
    M = coo_matrix((base["M"].ravel(), (rows, cols)), shape=(n, n)).tocsr()[free][:, free]
    # load for omega=1 is i*int e_z.phi; recover it from the base solve
    load1 = (C/mu - (eps+0j)*M) @ base["coef"][free]
    out = {}
    for sigma in sigmas:
        norms = []
        for om in omegas:
            A = (C/mu - om**2*(eps+1j*sigma/om)*M).tocsc()
            c = spsolve(A, om*load1)
            norms.append(float(np.sqrt(abs(np.vdot(c, M @ c)))))
        out[sigma] = norms
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16, 32])
    p.add_argument("--max-l", type=int, default=16, help="finest m for box/L-shape")
    p.add_argument("--omega", type=float, default=2.0)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--skip-sweep", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    check = one_edge_check(a.omega, 1.0, a.sigma)
    print("one-edge check:", check)
    rows = convergence(["cube"], a.levels, a.omega, 1.0, 1.0, a.sigma)
    small = [m for m in a.levels if m <= a.max_l]
    rows += convergence(["box", "l-shape"], small, a.omega, 1.0, 1.0, a.sigma)
    data = dict(one_edge_check={k: str(v) for k, v in check.items()}, runs=rows)

    if not a.skip_sweep:
        omegas = np.linspace(3.0, 6.0, 301)
        sweep = resonance_sweep(8, omegas, [0.0, 0.05, 0.2, 1.0])
        data["sweep"] = dict(m=8, omegas=omegas.tolist(), norms={str(k): v for k, v in sweep.items()})
    (a.out / "results.json").write_text(json.dumps(data, indent=2, default=float))
    print("wrote", a.out / "results.json")


if __name__ == "__main__":
    main()
