"""Sample resting poses of CAD models for the score refinement in ``gdet/cad.py``.

The tables in ``assets/`` were built from the official BOP models with this script. Poses of equal
probability can be ordered differently by other platforms, so use the provided tables to reproduce
the submissions. Requires ``pip install trimesh networkx``.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh

TUMBLED_SHARE, TUMBLED_POSES = .25, 48


def sphere_directions(n):
    i = np.arange(n) + .5
    phi, theta = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def resting_poses(path, rng):
    mesh = trimesh.load(path, force='mesh', process=False)
    hull = mesh.convex_hull
    center = mesh.center_mass if mesh.is_watertight else hull.center_mass
    vertices = np.asarray(hull.vertices)
    vertices = vertices[np.unique((vertices @ sphere_directions(90).T).argmax(0))]
    with np.errstate(invalid='ignore'):
        poses, p = hull.compute_stable_poses(center_mass=center, sigma=0., n_samples=1, threshold=0.)
    keep = np.isfinite(p) & (p > 0)
    poses, p = poses[keep], p[keep] / p[keep].sum()
    best = np.argsort(-p)[:10]
    selected = [(p[i], poses[i][:3, :3]) for i in best]
    if p[best].sum() < .9:  # Round parts rest on many small facets. Sample them.
        selected = [(1 / 24, poses[i][:3, :3]) for i in rng.choice(len(p), 24, p=p)]
    rotations, weights, turns = [], [], 16 if len(selected) <= 10 else 4
    for share, rotation in selected:
        for k in range(turns):
            a = 2 * np.pi * (k + rng.random() * .5) / turns
            spin = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            rotations.append(spin @ rotation)
            weights.append(share / turns)
    rotations += [random_rotation(rng) for _ in range(TUMBLED_POSES)]
    weights = np.array(weights) / sum(weights) * (1 - TUMBLED_SHARE)
    weights = np.r_[weights, np.full(TUMBLED_POSES, TUMBLED_SHARE / TUMBLED_POSES)]
    return dict(vertices=vertices, rotations=np.stack(rotations), weights=weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', type=Path, help='folder with obj_*.ply files')
    parser.add_argument('output', type=Path, help='.npz file to write')
    parser.add_argument('--rng-offset', type=int, default=0, help='3009 was used for ITODD-MV')
    args = parser.parse_args()
    bits = np.random.PCG64(0)
    bits.advance(args.rng_offset)
    rng, table = np.random.Generator(bits), {}
    for path in sorted(args.models.glob('obj_*.ply')):
        for name, value in resting_poses(path, rng).items():
            table[f'{int(path.stem[4:])}/{name}'] = value
    np.savez_compressed(args.output, **table)


if __name__ == '__main__':
    main()
