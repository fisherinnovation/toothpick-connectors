"""Renders images/shapes.png and images/socket-cross-section.png from stl/2.2mm.
Usage: python3 src/render_images.py
"""
import glob, os, trimesh, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STL = os.path.join(ROOT, 'stl', '2.2mm')
IMG = os.path.join(ROOT, 'images')
names = {"01":"Straight","02":"90° Corner","03":"T","04":"Plus (4-way)","05":"60° Angle","06":"120° Angle",
 "07":"Y (3-way)","08":"Star (6-way)","09":"3D Corner","10":"3D T (4-way)","11":"3D 5-way","12":"3D Plus (6-way)*","13":"Tetrahedron Vertex"}
files = sorted(glob.glob(os.path.join(STL, '*.stl')))
def draw(ax, m, elev=30, azim=-58):
    v = m.vertices - m.bounds.mean(0); tris = v[m.faces]
    L = np.array([0.35, -0.45, 0.82]); L /= np.linalg.norm(L)
    s = np.clip(m.face_normals @ L, 0, 1)
    base = np.array([1.0, 0.55, 0.08])
    col = np.clip(base[None]*(0.38 + 0.62*s[:,None]) + 0.18*s[:,None]**12, 0, 1)
    ax.add_collection3d(Poly3DCollection(tris, facecolors=col, edgecolor='none'))
    r = 13.5; ax.set_xlim(-r, r); ax.set_ylim(-r, r); ax.set_zlim(-r, r)
    ax.set_box_aspect((1,1,1)); ax.view_init(elev, azim); ax.axis('off')
fig = plt.figure(figsize=(16, 12), facecolor='#f4f1ec')
fig.suptitle("Toothpick Connectors — 13 shapes", fontsize=26, fontweight='bold', y=0.975, color='#222')
for i, f in enumerate(files):
    ax = fig.add_subplot(4, 4, i+1, projection='3d', facecolor='#f4f1ec')
    draw(ax, trimesh.load(f))
    ax.set_title(names[os.path.basename(f)[:2]], fontsize=15, color='#333', y=0.9)
ax = fig.add_subplot(4, 4, 15); ax.axis('off')
ax.text(0, 0.6, "Deep tapered sockets grip\nstandard round toothpicks\n\n* needs supports", fontsize=15, color='#444', va='center')
plt.subplots_adjust(left=0, right=1, bottom=0, top=0.93, wspace=0, hspace=0.05)
plt.savefig(os.path.join(IMG, 'shapes.png'), dpi=100, facecolor=fig.get_facecolor())

# socket explainer
m = trimesh.load(os.path.join(STL, '01_straight.stl'))
sec = m.section(plane_origin=[0,0,m.bounds[0][2]+2.25], plane_normal=[0,0,1])
fig, ax = plt.subplots(figsize=(16, 8), facecolor='#f4f1ec'); ax.set_facecolor('#f4f1ec')
c = m.bounds.mean(0)
for e in sec.discrete: ax.fill(e[:,0]-c[0], e[:,1]-c[1], color='#ff8c14'); ax.plot(e[:,0]-c[0], e[:,1]-c[1], color='#7a3d00', lw=1.5)
# toothpick silhouettes
def pick(x0, direction):
    xs = np.array([0, 10, 30]); r = np.array([0.25, 1.025, 1.025])
    X = x0 + direction*np.r_[xs, xs[::-1]]; Y = np.r_[r, -r[::-1]]
    ax.fill(X, Y, color='#e8c9a0', alpha=0.85, ec='#9b7650', lw=1.2)
pick(-2.0, -1)
pick(  2.0, 1)
ax.annotate("", xy=(2, -6), xytext=(16, -6), arrowprops=dict(arrowstyle='<->', color='#333', lw=1.5))
ax.text(9, -7.8, "14 mm deep", fontsize=18, ha='center', color='#333')
ax.annotate("10 mm taper matches\nthe toothpick point", xy=(7, 0.9), xytext=(4, 8), fontsize=16, ha='center', color='#333', arrowprops=dict(arrowstyle='->', color='#333'))
ax.annotate("4 mm straight section\ngrips the shaft", xy=(14, 1.1), xytext=(20, 8), fontsize=16, ha='center', color='#333', arrowprops=dict(arrowstyle='->', color='#333'))
ax.set_title("Cross-section: tapered sockets", fontsize=26, fontweight='bold', color='#222')
ax.set_xlim(-32, 32); ax.set_ylim(-11, 13); ax.set_aspect('equal'); ax.axis('off')
plt.savefig(os.path.join(IMG, 'socket-cross-section.png'), dpi=100, facecolor=fig.get_facecolor())
