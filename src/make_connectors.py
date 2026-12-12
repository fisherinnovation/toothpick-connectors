"""Toothpick connector generator.

Usage:
    python3 src/make_connectors.py                 # 2.2, 2.3 and 2.4 mm sets + fit-test gauge
    python3 src/make_connectors.py 2.25 2.5        # any hole sizes you like
    python3 src/make_connectors.py --out my_stls 2.2

Writes stl/<size>mm/*.stl for each hole size, plus stl/fit-test/fit_test_gauge.stl.
"""
import argparse, os, math
import numpy as np
from manifold3d import Manifold
import trimesh

Q = 48

ARM_R = 2.75        # outer radius of each sleeve (5.5 mm diameter)
HUB_R = 4.5         # radius of the central ball
# Toothpick profile (measured): ~2.05 mm shaft, ~10 mm taper to a ~0.5 mm point
PICK_D = 2.05
TAPER_LEN = 10.0    # length of the tapered point
POINT_D = 0.5       # diameter at the very tip
STRAIGHT = 4.0      # straight full-diameter section of socket before the taper
HOLE_DEPTH = STRAIGHT + TAPER_LEN   # 14 mm: whole point + 4 mm of shaft goes in
CORE = 2.0          # distance from centre to the bottom of each socket
TIP = CORE + HOLE_DEPTH             # distance from centre to the end of each sleeve
CHAMFER = 0.5       # lead-in at the mouth of each hole
FLAT = 2.25         # flat-bottom cut height below the arm axis (for bed adhesion)


def align_z_to(d):
    """3x4 affine matrix rotating +Z onto unit vector d."""
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    z = np.array([0, 0, 1.0])
    v = np.cross(z, d); c = float(np.dot(z, d))
    if np.linalg.norm(v) < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    return np.hstack([R, np.zeros((3, 1))])


def socket(hole_d):
    """Tapered socket along -Z with its mouth at z=0, shaped like the toothpick
    end but with the same clearance (hole_d - PICK_D) all the way down."""
    hr = hole_d / 2
    end_r = max(POINT_D / 2 + (hole_d - PICK_D) / 2, 0.35)
    straight = Manifold.cylinder(STRAIGHT + 1, hr, quality=Q).translate([0, 0, -STRAIGHT])
    taper = Manifold.cylinder(TAPER_LEN + 0.01, end_r, hr, quality=Q).translate([0, 0, -HOLE_DEPTH])
    cham = Manifold.cylinder(CHAMFER + 0.01, hr, hr + CHAMFER, quality=Q).translate([0, 0, -CHAMFER])
    return straight + taper + cham


def connector(dirs, hole_d, flat=True, flat_z=None):
    body = Manifold.sphere(HUB_R, Q)
    holes = []
    for d in dirs:
        M = align_z_to(d)
        body = body + Manifold.cylinder(TIP, ARM_R, quality=Q).transform(M)
        holes.append(socket(hole_d).translate([0, 0, TIP]).transform(M))
    for h in holes:
        body = body - h
    if flat:
        z0 = -FLAT if flat_z is None else flat_z
        body = body ^ Manifold.cube([200, 200, 200]).translate([-100, -100, z0])
    # sit on the bed at z = 0
    mesh = body.to_mesh()
    v = np.asarray(mesh.vert_properties)[:, :3]
    body = body.translate([0, 0, -v[:, 2].min()])
    return body


def planar(angles_deg):
    return [(math.cos(math.radians(a)), math.sin(math.radians(a)), 0) for a in angles_deg]


def tetra_vertex():
    # three edges of a regular tetrahedron leaving one vertex, pointing up and out
    # each edge sits 35.26 deg from the vertical axis, so arms are 60 deg apart
    # and print upward without supports
    tilt = math.acos(math.sqrt(2 / 3))
    return [(math.sin(tilt) * math.cos(math.radians(a)),
             math.sin(tilt) * math.sin(math.radians(a)),
             math.cos(tilt)) for a in (90, 210, 330)]


SHAPES = {
    # file name: (arm directions, flat bottom for printing?)
    "01_straight":                  (planar([0, 180]), True),
    "02_corner_90":                 (planar([0, 90]), True),
    "03_tee":                       (planar([0, 90, 180]), True),
    "04_plus_4way":                 (planar([0, 90, 180, 270]), True),
    "05_angle_60":                  (planar([0, 60]), True),
    "06_angle_120":                 (planar([0, 120]), True),
    "07_y_3way":                    (planar([90, 210, 330]), True),
    "08_star_6way":                 (planar([0, 60, 120, 180, 240, 300]), True),
    "09_3d_corner_3way":            ([(1, 0, 0), (0, 1, 0), (0, 0, 1)], True),
    "10_3d_tee_4way":               ([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, 0, 1)], True),
    "11_3d_5way":                   (planar([0, 90, 180, 270]) + [(0, 0, 1)], True),
    "12_3d_plus_6way_supports":     (planar([0, 90, 180, 270]) + [(0, 0, 1), (0, 0, -1)], False),
    "13_tetrahedron_vertex":        (tetra_vertex(), True),
}


def gauge(sizes):
    pitch = 8.0
    w = pitch * len(sizes) + 4
    depth = HOLE_DEPTH + 3
    block = Manifold.cube([w, depth, 6])
    for i, s in enumerate(sizes):
        x = 2 + pitch * i + pitch / 2
        # tapered socket into the front face, same orientation as connector arms
        block = block - socket(s).transform(align_z_to((0, -1, 0))).translate([x, 0, 3])
        # i+1 small dimples on top near the back to identify the size
        for k in range(i + 1):
            block = block - Manifold.sphere(0.6).translate([x - (i * 1.2) / 2 + k * 1.2, depth - 1.5, 6])
    return block


def save(man, path):
    m = man.to_mesh()
    tm = trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts))
    assert tm.is_watertight, path
    tm.export(path)
    return tm


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sizes", nargs="*", type=float, default=[2.2, 2.3, 2.4], help="hole diameters in mm")
    ap.add_argument("--out", default=os.path.join(root, "stl"), help="output folder (default: stl/)")
    args = ap.parse_args()
    for hd in args.sizes:
        folder = os.path.join(args.out, f"{hd:g}mm")
        os.makedirs(folder, exist_ok=True)
        for name, (dirs, flat) in SHAPES.items():
            save(connector(dirs, hd, flat), os.path.join(folder, f"{name}.stl"))
        print(f"wrote {len(SHAPES)} connectors to {folder}")
    fit = os.path.join(args.out, "fit-test")
    os.makedirs(fit, exist_ok=True)
    save(gauge([2.1, 2.2, 2.3, 2.4, 2.5, 2.6]), os.path.join(fit, "fit_test_gauge_2.1-2.6mm.stl"))
    print(f"wrote fit-test gauge to {fit}")
