"""Zero-copy PBC-aware adsorption site frames and fast pose generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from arrayff.neighbors import MICKDTree, cartesian_lattice_shifts
from ase.data import covalent_radii as COV_R
from graphatoms.geometry.neighbors import SpatialNeighborIndex
from graphatoms.geometry.sample import antipodal_fibonacci_lattice
from scipy.spatial.transform import Rotation as Rot

from adsorption.geometry.mic import displacements_mic

if TYPE_CHECKING:
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph


class _ImageTree(Protocol):
    """Structural interface shared by ArrayFF and GraphAtoms ``MICKDTree``."""

    cutoff: float

    def query_all_images(
        self,
        p1: np.ndarray,
        cutoff: float | None = None,
        *,
        workers: int = 1,
        wrapped: bool = False,
        vector_convention: Literal[
            "target_minus_query", "query_minus_target"
        ] = "target_minus_query",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return every periodic image within ``cutoff``."""
        ...

__all__ = [
    "SiteFrame",
    "compute_site_frame",
    "generate_adsorption_poses",
]


@dataclass(frozen=True, slots=True)
class SiteFrame:
    """Right-handed orthonormal local coordinate frame at an adsorption site.

    Attributes:
        center: MIC-unwrapped centroid of the site core atoms ``(3,)``.
        normal: Unit outward surface normal ``(3,)`` pointing into the open
            hemisphere.
        tangent1: First unit tangent vector orthogonal to ``normal`` ``(3,)``.
        tangent2: Second unit tangent vector ``cross(normal, tangent1)``.
        core_radius: Maximum distance from ``center`` to the core atoms (in A).
    """

    center: np.ndarray
    normal: np.ndarray
    tangent1: np.ndarray
    tangent2: np.ndarray
    core_radius: float = 0.0


def _orthonormal_tangents(
    normal: np.ndarray, hint: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Build a right-handed ``(t1, t2)`` basis orthogonal to ``normal``."""
    n_vec = normal / np.linalg.norm(normal)
    t1: np.ndarray | None = None
    if hint is not None:
        proj = hint - float(np.dot(hint, n_vec)) * n_vec
        norm_p = float(np.linalg.norm(proj))
        if norm_p > 1e-6:
            t1 = proj / norm_p
    if t1 is None:
        ref = (
            np.array([1.0, 0.0, 0.0])
            if abs(float(n_vec[0])) < 0.9
            else np.array([0.0, 1.0, 0.0])
        )
        t1 = np.cross(n_vec, ref)
        t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(n_vec, t1)
    t2 = t2 / np.linalg.norm(t2)
    return t1, t2


def _rotation_aligning(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix mapping unit ``src`` to ``dst``."""
    a = np.asarray(src, dtype=float)
    b = np.asarray(dst, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3, dtype=float)
    a = a / na
    b = b / nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=float)
    if c < -1.0 + 1e-10:
        axis, _ = _orthonormal_tangents(a)
        return Rot.from_rotvec(np.pi * axis).as_matrix()
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    k = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=float,
    )
    return np.eye(3, dtype=float) + k + (k @ k) * ((1.0 - c) / (s * s))


def compute_site_frame(
    sys: SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    *,
    spatial_index: SpatialNeighborIndex | MICKDTree | None = None,
    cutoff: float = 6.0,
    n_samples: int = 256,
) -> SiteFrame:
    """Compute a PBC-safe local coordinate frame for an adsorption site.

    MIC-unwraps ``core_indices`` around the first core atom and estimates the
    outward open-cone normal using a Fibonacci spherical lattice against all
    neighbouring atoms within ``cutoff``.
    """
    core = np.unique(np.asarray(core_indices, dtype=np.intp).ravel())
    if core.size == 0:
        raise ValueError("core_indices must be non-empty.")
    if int(core[0]) < 0 or int(core[-1]) >= sys.natoms:
        raise IndexError(
            f"core_indices out of bounds for system of size {sys.natoms}."
        )
    if cutoff <= 0.0 or not np.isfinite(cutoff):
        raise ValueError(f"cutoff must be positive, got {cutoff!r}.")

    positions = np.asarray(sys.positions, dtype=float)
    numbers = np.asarray(sys.numbers, dtype=np.int64)
    is_per = bool(sys.is_periodic)
    cell = sys.ase_cell.array if is_per else np.zeros((3, 3), dtype=float)
    pbc = (
        np.asarray(sys.ase_pbc, dtype=bool).reshape(3)
        if is_per
        else np.zeros(3, dtype=bool)
    )

    core_pos = positions[core].copy()
    if len(core) > 1 and is_per:
        # Compact spanning-tree MIC unwrap around core[0] (skew-cell safe).
        ref = core_pos[0]
        core_pos = ref + displacements_mic(core_pos - ref, cell, pbc)

    center = core_pos.mean(axis=0)
    core_radius = (
        float(np.max(np.linalg.norm(core_pos - center, axis=1)))
        if len(core) > 1
        else 0.0
    )

    tree: _ImageTree | None = None
    if (
        isinstance(spatial_index, SpatialNeighborIndex)
        and spatial_index.cutoff >= cutoff
    ):
        tree = spatial_index.tree
    elif (
        spatial_index is not None
        and callable(getattr(spatial_index, "query_all_images", None))
        and float(getattr(spatial_index, "cutoff", -1.0)) >= cutoff
    ):
        tree = spatial_index  # type: ignore[assignment]
    if tree is None:
        tree = MICKDTree(
            positions,
            cell=cell if is_per else None,
            pbc=pbc if is_per else False,
            cutoff=float(cutoff),
        )

    _, j_orig, dists, disp = tree.query_all_images(
        center.reshape(1, 3), cutoff=float(cutoff)
    )
    keep = dists > 1e-4
    if np.any(keep):
        v = disp[keep]
        d = dists[keep]
        r_nbr = COV_R[numbers[j_orig[keep]]]
        v_hat = v / d[:, None]
        sin_alpha = np.minimum(0.9999, r_nbr / np.maximum(d, 1e-6))
        cos_alpha = np.sqrt(np.maximum(0.0, 1.0 - sin_alpha * sin_alpha))
        alpha = np.arccos(np.clip(cos_alpha, -1.0, 1.0))

        dirs = antipodal_fibonacci_lattice(max(64, int(n_samples)))
        dots = np.clip(dirs @ v_hat.T, -1.0, 1.0)
        ang = np.arccos(dots) - alpha[None, :]
        clearance = np.min(ang, axis=1)
        best_val = float(np.max(clearance))
        top = clearance >= best_val - 0.08
        top_dirs = dirs[top]
        # Over-core cone cap: keep directions clustering around the best ray
        # (prevents antipodal cancellation on symmetric 2D sheets such as
        # graphene/h-BN, breaking symmetric ties toward +z).
        best_indices = np.flatnonzero(clearance >= best_val - 1e-4)
        best_idx = int(
            best_indices[int(np.argmax(dirs[best_indices, 2]))]
        )
        anchor_dir = dirs[best_idx]
        same_hemi = (top_dirs @ anchor_dir) > 0.0
        mean_dir = top_dirs[same_hemi].mean(axis=0)
        norm_m = float(np.linalg.norm(mean_dir))
        if norm_m > 1e-6:
            normal = mean_dir / norm_m
        else:
            normal = anchor_dir.copy()
    else:
        normal = np.array([0.0, 0.0, 1.0], dtype=float)

    hint = core_pos[1] - core_pos[0] if len(core) >= 2 else None
    t1, t2 = _orthonormal_tangents(normal, hint=hint)
    return SiteFrame(
        center=center,
        normal=normal,
        tangent1=t1,
        tangent2=t2,
        core_radius=core_radius,
    )


def _gas_molecular_axes(
    pos: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return principal axes ``(e1, e2, e3)`` and singular values ``s``."""
    centered = pos - pos.mean(axis=0)
    if len(pos) <= 1:
        return (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
            np.zeros(3),
        )
    _, s, vt = np.linalg.svd(centered, full_matrices=True)
    e1, e2, e3 = vt[0], vt[1], vt[2]
    if float(np.dot(np.cross(e1, e2), e3)) < 0.0:
        e3 = -e3
    s_pad = np.zeros(3, dtype=float)
    s_pad[: len(s)] = s
    return e1, e2, e3, s_pad


def generate_adsorption_poses(
    sys: SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    gas: Gas,
    *,
    max_poses: int | None = None,
    spatial_index: SpatialNeighborIndex | None = None,
    anchor_mode: Literal["auto", "com"] | Sequence[int] = "auto",
    height_scale: float = 1.0,
    clash_scale: float = 0.75,
    n_azimuth: int = 6,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Generate collision-free adsorbate coordinates ``(K, n_gas, 3)``.

    Never copies the full substrate ``Atoms`` or ``SysGraph``. Positions are
    constructed in the local :class:`SiteFrame` and filtered for steric clashes
    through :class:`SpatialNeighborIndex`.

    Args:
        sys: Target substrate ``SysGraph``.
        core_indices: Atom indices forming the adsorption site core.
        gas: Adsorbate ``Gas`` molecule.
        max_poses: Optional cap on the number of returned poses.
        spatial_index: Optional prebuilt ``SpatialNeighborIndex`` for ``sys``.
        anchor_mode: Passed to ``Gas.get_anchor_candidates``.
        height_scale: Multiplier on the covalent bond height (default ``1.0``).
        clash_scale: Steric-clash threshold fraction of covalent radii sum.
        n_azimuth: Azimuthal rotations around the site normal.
        rng: Optional ``np.random.Generator`` or seed for deterministic
            subsampling when ``max_poses`` is smaller than candidate count.

    Returns:
        ``(K, n_gas, 3)`` ``float64`` array of collision-free adsorbate
        coordinates.
    """
    n_gas = gas.natoms
    if n_gas == 0:
        return np.empty((0, 0, 3), dtype=float)
    if max_poses is not None and int(max_poses) <= 0:
        return np.empty((0, n_gas, 3), dtype=float)

    core = np.unique(np.asarray(core_indices, dtype=np.intp).ravel())
    if spatial_index is None:
        spatial_index = SpatialNeighborIndex.from_sysgraph(sys, max_cutoff=6.0)
    frame = compute_site_frame(sys, core, spatial_index=spatial_index)

    core_r_mean = float(np.mean(COV_R[sys.numbers[core]]))
    g_nums = np.asarray(gas.numbers, dtype=np.int64)
    g_pos = np.asarray(gas.positions, dtype=float)
    g_com = g_pos.mean(axis=0)
    e1, _, e3, s_vals = _gas_molecular_axes(g_pos)
    is_linear = n_gas >= 2 and s_vals[1] <= 1e-3 * max(float(s_vals[0]), 1.0)
    is_planar = (
        n_gas >= 3
        and not is_linear
        and s_vals[2] <= 0.05 * max(float(s_vals[0]), 1.0)
    )

    anchors = gas.get_anchor_candidates(mode=anchor_mode)
    az_steps = max(1, int(n_azimuth))
    az_angles = np.linspace(0.0, 2.0 * np.pi, az_steps, endpoint=False)

    def _safe_height(r_ads: float) -> float:
        r_bond = (core_r_mean + r_ads) * float(height_scale)
        h_min = max(0.8, 0.5 * r_bond)
        h_sq = r_bond * r_bond - frame.core_radius * frame.core_radius
        return float(np.sqrt(max(h_min * h_min, h_sq)))

    candidates: list[np.ndarray] = []
    for anc in anchors:
        if len(anc) == 0:
            r_ads = float(np.mean(COV_R[g_nums]))
            h = _safe_height(r_ads)
            local = g_pos - g_com
            if is_linear or is_planar:
                rot0 = _rotation_aligning(e3, frame.normal)
                base = local @ rot0.T
            else:
                base = local.copy()
            angles = [0.0] if n_gas == 1 else az_angles.tolist()
            for theta in angles:
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                pose = base @ rz.T + (frame.center + h * frame.normal)
                candidates.append(pose)
        elif len(anc) == 1:
            idx = anc[0]
            r_ads = float(COV_R[g_nums[idx]])
            h = _safe_height(r_ads)
            local = g_pos - g_pos[idx]
            if n_gas == 1:
                candidates.append(
                    (frame.center + h * frame.normal).reshape(1, 3)
                )
                continue
            others = np.delete(local, idx, axis=0)
            outward = others.mean(axis=0)
            center_anchored_linear = False
            if float(np.linalg.norm(outward)) < 1e-6:
                if is_linear:
                    # Center-anchored symmetric linear molecule (e.g. CO2):
                    # align axis parallel to surface and scan azimuth.
                    outward, _ = _orthonormal_tangents(e1)
                    center_anchored_linear = True
                else:
                    outward = e1
            rot0 = _rotation_aligning(outward, frame.normal)
            base = local @ rot0.T
            angles = (
                [0.0]
                if (is_linear and not center_anchored_linear)
                else az_angles.tolist()
            )
            for theta in angles:
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                pose = base @ rz.T + (frame.center + h * frame.normal)
                candidates.append(pose)
        elif len(anc) == 2:
            a0, a1 = anc[0], anc[1]
            mid = 0.5 * (g_pos[a0] + g_pos[a1])
            local = g_pos - mid
            bond_vec = g_pos[a1] - g_pos[a0]
            if float(np.linalg.norm(bond_vec)) < 1e-6:
                continue
            mx = bond_vec / np.linalg.norm(bond_vec)
            out_raw = local.mean(axis=0)
            out_proj = out_raw - float(np.dot(out_raw, mx)) * mx
            if float(np.linalg.norm(out_proj)) < 1e-6:
                out_proj = e3 - float(np.dot(e3, mx)) * mx
            if float(np.linalg.norm(out_proj)) < 1e-6:
                out_proj, _ = _orthonormal_tangents(mx)
            mz = out_proj / np.linalg.norm(out_proj)
            my = np.cross(mz, mx)
            m_basis = np.column_stack([mx, my, mz])
            r_ads = 0.5 * float(COV_R[g_nums[a0]] + COV_R[g_nums[a1]])
            h = _safe_height(r_ads)
            for theta in az_angles.tolist():
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                t1 = rz @ frame.tangent1
                t2 = rz @ frame.tangent2
                s_basis = np.column_stack([t1, t2, frame.normal])
                rot_mat = s_basis @ m_basis.T
                pose = local @ rot_mat.T + (frame.center + h * frame.normal)
                candidates.append(pose)
        else:
            # Multidentate (>= 3) anchors: SVD plane alignment onto site normal.
            anc_idx = np.asarray(anc, dtype=np.intp)
            anc_pos = g_pos[anc_idx]
            anc_mid = anc_pos.mean(axis=0)
            local = g_pos - anc_mid
            anc_rel = anc_pos - anc_mid
            _, _, vt_a = np.linalg.svd(anc_rel, full_matrices=True)
            mz = vt_a[2]
            if float(np.linalg.norm(mz)) < 1e-8:
                mz = e3
            mz = mz / np.linalg.norm(mz)
            out_raw = local.mean(axis=0)
            if float(np.dot(out_raw, mz)) < 0.0:
                mz = -mz
            mx_hint = vt_a[0]
            mx, my = _orthonormal_tangents(mz, hint=mx_hint)
            m_basis = np.column_stack([mx, my, mz])
            r_ads = float(np.mean(COV_R[g_nums[anc_idx]]))
            h = _safe_height(r_ads)
            for theta in az_angles.tolist():
                rz = Rot.from_rotvec(theta * frame.normal).as_matrix()
                t1 = rz @ frame.tangent1
                t2 = rz @ frame.tangent2
                s_basis = np.column_stack([t1, t2, frame.normal])
                rot_mat = s_basis @ m_basis.T
                pose = local @ rot_mat.T + (frame.center + h * frame.normal)
                candidates.append(pose)

    # Precompute non-zero periodic lattice shifts for self-image clash checks.
    is_per = bool(sys.is_periodic)
    self_shifts: np.ndarray | None = None
    pair_cut_mat: np.ndarray | None = None
    if is_per:
        cell_arr = np.asarray(sys.ase_cell.array, dtype=float)
        pbc_arr = np.asarray(sys.ase_pbc, dtype=bool).reshape(3)
        g_cov = np.asarray(COV_R[g_nums], dtype=float)
        pair_cut_mat = (g_cov[:, None] + g_cov[None, :]) * float(clash_scale)
        g_span = float(
            np.linalg.norm(g_pos - g_com, axis=1).max() if n_gas > 1 else 0.0
        )
        reach = 2.0 * g_span + float(pair_cut_mat.max()) + 0.1
        shifts = cartesian_lattice_shifts(cell_arr, pbc_arr, reach)
        nonzero = np.linalg.norm(shifts, axis=1) > 1e-6
        if np.any(nonzero):
            self_shifts = shifts[nonzero]

    valid: list[np.ndarray] = []
    for pose in candidates:
        if spatial_index.has_steric_clash(
            pose, g_nums, scale=float(clash_scale)
        ):
            continue
        if self_shifts is not None and pair_cut_mat is not None:
            diff = pose[None, :, :] - pose[:, None, :]
            img_d = np.linalg.norm(
                diff[None, :, :, :] + self_shifts[:, None, None, :], axis=-1
            )
            if bool(np.any(img_d < pair_cut_mat[None, :, :])):
                continue
        if any(float(np.max(np.abs(pose - prev))) < 1e-3 for prev in valid):
            continue
        valid.append(pose)

    if not valid:
        return np.empty((0, n_gas, 3), dtype=float)
    if max_poses is not None and len(valid) > int(max_poses):
        cap = int(max_poses)
        if rng is None:
            idx_sel = np.linspace(0, len(valid) - 1, cap, dtype=int)
            valid = [valid[i] for i in idx_sel]
        else:
            gen = (
                rng
                if isinstance(rng, np.random.Generator)
                else np.random.default_rng(int(rng))
            )
            chosen = np.sort(gen.choice(len(valid), size=cap, replace=False))
            valid = [valid[int(i)] for i in chosen]
    return np.stack(valid, axis=0)
