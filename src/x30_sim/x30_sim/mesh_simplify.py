"""Vertex-clustering decimation of the robot's visual meshes (OBJ / binary STL -> OBJ), numpy only.

The upstream X30 meshes hold about 1.3 million vertices (shank.obj alone 210 k, four times). Every Gazebo sensor frame re-renders them,
which costs about 100 ms per frame under software rendering and made the simulator run at 0.2x real time even with tiny sensors.
The robot's own visuals matter little to the sensors (lidar self-hits are masked, the cameras look forward), so a coarse copy is used.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str]:
    """Vertices, triangles, material index per triangle, material names, mtllib file name ('' if none)."""
    verts, faces, face_mat, mats, mtllib, cur = [], [], [], [], '', 0
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('mtllib '):
                mtllib = line.split(None, 1)[1].strip()
            elif line.startswith('usemtl '):
                name = line.split(None, 1)[1].strip()
                if name not in mats:
                    mats.append(name)
                cur = mats.index(name)
            elif line.startswith('v '):
                verts.append(line.split()[1:4])
            elif line.startswith('f '):
                idx = [int(tok.split('/')[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                for k in range(1, len(idx) - 1):          # triangulate fans
                    faces.append((idx[0], idx[k], idx[k + 1]))
                    face_mat.append(cur)
    return (np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64),
            np.asarray(face_mat, dtype=np.int64), mats, mtllib)


def read_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = Path(path).read_bytes()
    if data[:5] == b'solid' and b'facet' in data[:300]:
        raise ValueError('ascii STL not supported')
    n = struct.unpack('<I', data[80:84])[0]
    rec = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), count=n, offset=84)
    tri = rec['v'].reshape(-1, 3).astype(np.float64)
    verts, inv = np.unique(tri.round(6), axis=0, return_inverse=True)
    return verts, inv.reshape(-1, 3)


def cluster(verts: np.ndarray, faces: np.ndarray, voxel: float,
            mat: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge all vertices inside a voxel into their mean; drop degenerate faces."""
    keys = np.floor(verts / voxel).astype(np.int64)
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    new_v = np.zeros((len(first), 3))
    np.add.at(new_v, inv, verts)
    new_v /= np.bincount(inv, minlength=len(first))[:, None]
    f = inv[faces]
    m = np.zeros(len(f), dtype=np.int64) if mat is None else mat
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f, m = f[ok], m[ok]
    if len(f):  # drop duplicate faces but keep winding (sorting would flip normals) and the material
        _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
        f, m = f[np.sort(keep)], m[np.sort(keep)]
    return new_v, f, m


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth normals; without them Gazebo shades every triangle flat and the robot looks ragged."""
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    n = np.zeros_like(verts)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(length > 1e-12, length, 1.0)


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, mat: np.ndarray | None = None,
              mats: list[str] | None = None, mtllib: str = '') -> None:
    normals = vertex_normals(verts, faces)
    with open(path, 'w', encoding='utf-8') as out:
        out.write('# decimated by x30_sim.mesh_simplify\n')
        if mtllib and mats:
            out.write(f'mtllib {mtllib}\n')
        for v in verts:
            out.write(f'v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n')
        for n in normals:
            out.write(f'vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n')
        order = np.argsort(mat, kind='stable') if mat is not None and mats else np.arange(len(faces))
        last = -1
        for i in order:
            if mats and mat is not None and mat[i] != last:
                last = mat[i]
                out.write(f'usemtl {mats[last]}\n')
            t = faces[i] + 1
            out.write(f'f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n')


def simplified_copy(src: Path, out_dir: Path, voxel: float) -> Path:
    """Return the path of the decimated OBJ for src (created on first use, reused afterwards)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f'{src.stem}_n{voxel * 1000:g}mm.obj'  # "n": smooth normals + materials (older _v copies lacked both)
    if dst.is_file():
        return dst
    if src.suffix.lower() == '.stl':
        verts, faces = read_stl(src)
        mat, mats, mtllib = None, [], ''
    else:
        verts, faces, mat, mats, mtllib = read_obj(src)
    nv, nf, nm = cluster(verts, faces, voxel, mat)
    write_obj(dst, nv, nf, nm, mats, mtllib)
    if mtllib and (src.parent / mtllib).is_file():
        (out_dir / mtllib).write_bytes((src.parent / mtllib).read_bytes())
    return dst
