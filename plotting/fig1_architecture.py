"""Figure 1: dual-head architecture of YOLO26n, with the YOLOv10n differences.
Layers follow Ultralytics 8.4.226: cfg/models/26/yolo26.yaml, cfg/models/v10/yolov10n.yaml, nn/modules/head.py.
Usage: python fig1_architecture.py      (writes ../figures/Fig1_architecture.png)"""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
PHOTO = ROOT / "figdata" / "images" / "0000295_02400_d_0000033.jpg"   # VisDrone validation image
OUT = ROOT / "figures" / "Fig1_architecture.png"
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from PIL import Image
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "savefig.bbox": "standard"})
W, H = 7.2, 5.75
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
INK = "#333333"; BLUE = "#0072B2"; ORANGE = "#A84B00"; RED = "#B00020"
C = dict(Conv="#CFE3F3", C3k2="#D5EBCB", SPPF="#FBE3B5", C2PSA="#F6CFCB", Upsample="#E4DAF0", Concat="#E3E3E3")
def rbox(x, y, w, h, fc, ec=INK, lw=.8, r=.04, z=3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))
def txt(x, y, s, fs=7, c="black", ha="center", va="center", w="normal", **k):
    return ax.text(x, y, s, fontsize=fs, color=c, ha=ha, va=va, fontweight=w, zorder=6, **k)
def line(p, c=INK, lw=.9, arrow=True, z=2):
    xs, ys = zip(*p)
    if arrow:
        ax.plot(xs[:-1], ys[:-1], c=c, lw=lw, zorder=z, solid_joinstyle="miter")
        ax.annotate("", xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle="-|>,head_width=.13,head_length=.26", color=c, lw=lw, shrinkA=0, shrinkB=0), zorder=z)
    else: ax.plot(xs, ys, c=c, lw=lw, zorder=z)
dot = lambda x, y, c=INK: ax.plot([x], [y], "o", ms=2.8, c=c, zorder=4)
BH, P, TOP = .225, .322, 5.12
Y = lambda i: TOP - i * P                     # row centre
def block(xc, i, name, w=.72, label=None):
    rbox(xc - w/2, Y(i) - BH/2, w, BH, C[name]); txt(xc, Y(i) - .008, label or name)
B, N1, N2 = 1.5, 2.72, 3.98
# zones
def zone(x0, x1, s, fc):
    rbox(x0, 1.63, x1 - x0, 3.99, fc, ec="none", r=.08, z=0); txt((x0+x1)/2, 5.46, s, 9, w="bold")
zone(.95, 1.98, "Backbone", "#F3F7FB"); zone(2.12, 4.45, "Neck", "#F5F9F2"); zone(5.32, 7.13, "Two heads", "#F7F7F7")
# input image, cropped 4:3, unaltered
im = Image.open(PHOTO).convert("RGB"); w, h = im.size; s = min(w, h*4/3); im = im.crop((int((w-s)/2), int((h-s*3/4)/2), int((w+s)/2), int((h+s*3/4)/2)))
ax.imshow(im, extent=(.06, .82, 4.835, 5.405), zorder=3, aspect="auto"); ax.set_xlim(0, W); ax.set_ylim(0, H)
ax.add_patch(plt.Rectangle((.06, 4.835), .76, .57, fill=False, ec=INK, lw=.8, zorder=4))
txt(.44, 4.72, "Drone image", va="top"); txt(.44, 4.58, "640 × 640", va="top")
line([(.82, Y(0)), (B-.36, Y(0))])
# backbone, layers 0-10 of yolo26.yaml
bb = ["Conv", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "Conv", "C3k2", "SPPF", "C2PSA"]
for i, n in enumerate(bb):
    block(B, i, n)
    if i: line([(B, Y(i-1)-BH/2), (B, Y(i)+BH/2)])
# neck, top-down: layers 11-16
for i, n in [(7, "Upsample"), (6, "Concat"), (5, "C3k2"), (4, "Upsample"), (3, "Concat"), (2, "C3k2")]: block(N1, i, n)
for a in (7, 6, 5, 4, 3): line([(N1, Y(a)+BH/2), (N1, Y(a-1)-BH/2)])
line([(B+.36, Y(6)), (N1-.36, Y(6))])
line([(B+.36, Y(4)), (2.24, Y(4)), (2.24, Y(3)), (N1-.36, Y(3))])
line([(N1, Y(10)), (N1, Y(7)-BH/2)]); dot(N1, Y(10))
# neck, bottom-up: layers 17-22
R = dict(c17=3.1, c18=4.1, c19=5.1, c20=6.9, c21=7.9, c22=8.9)
for k, n in zip(R, ["Conv", "Concat", "C3k2", "Conv", "Concat", "C3k2"]): block(N2, R[k], n)
for a, b in (("c17", "c18"), ("c18", "c19"), ("c19", "c20"), ("c20", "c21"), ("c21", "c22")): line([(N2, Y(R[a])-BH/2), (N2, Y(R[b])+BH/2)])
line([(N1+.36, Y(5)), (3.36, Y(5)), (3.36, Y(4.1)), (N2-.36, Y(4.1))])
line([(B+.36, Y(10)), (3.36, Y(10)), (3.36, Y(7.9)), (N2-.36, Y(7.9))])
# P3, P4, P5 feature maps
def fmap(i, name, size, s):
    x, y = 4.79, Y(i); k = .10
    ax.add_patch(Polygon([(x-s-k, y-s*.55), (x+s-k, y-s*.55), (x+s+k, y+s*.55), (x-s+k, y+s*.55)], closed=True, fc="#FFF4CC", ec=INK, lw=.8, zorder=3))
    txt(x, y, name, 8, w="bold"); txt(x, y-s*.55-.09, size)
    return x-s, x+s
BUS = 5.17
for i, n, z, s in [(2, "P3", "80 × 80", .21), (R["c19"], "P4", "40 × 40", .175), (R["c22"], "P5", "20 × 20", .15)]:
    l, r = fmap(i, n, z, s)
    x0 = N1+.36 if i == 2 else N2+.36
    line([(x0, Y(i)), (l, Y(i))]); line([(r, Y(i)), (BUS, Y(i))], arrow=False)
line([(N2, Y(2)), (N2, Y(3.1)+BH/2)]); dot(N2, Y(2))
line([(BUS, Y(2)), (BUS, Y(R["c22"]))], arrow=False)
dot(BUS, Y(R["c19"]))
# heads
def head(yc, col, tint, name, sub, o1, o2):
    rbox(5.52, yc-.42, .82, .84, tint, ec=col, lw=1.4); txt(5.93, yc+.19, name, 9, col, w="bold", linespacing=1.05); txt(5.93, yc-.2, sub, 7, linespacing=1.15)
    rbox(6.53, yc-.29, .54, .58, "white", ec=col, lw=1.0); txt(6.8, yc, o1 + "\n" + o2, 7, linespacing=1.2)
    line([(6.34, yc), (6.53, yc)], c=col, lw=1.1)
yA, yB = Y(3.05), Y(7.55)
head(yA, BLUE, "#E4EFF7", "NMS\nhead", "one-to-many\nmatching", "8,400\nboxes", "+ NMS")
head(yB, ORANGE, "#FBE9DD", "NMS-free\nhead", "one-to-one\nmatching", "top 300\nboxes", "no NMS")
line([(BUS, yA), (5.52, yA)], c=BLUE, lw=1.2); dot(BUS, yA); line([(BUS, yB), (5.52, yB)], c=ORANGE, lw=1.2); dot(BUS, yB)
for dx in (0, .045): ax.plot([5.31+dx]*2, [yB-.085, yB+.085], c=RED, lw=1.6, zorder=5)
txt(5.44, yB+.62, "Gradient stopped here in training", 7, RED, ha="left"); ax.plot([5.335, 5.335, 5.41], [yB+.11, yB+.62, yB+.62], c=RED, lw=.7, zorder=5)
txt(6.22, yB-.68, "Same layers in both heads,\nseparate weights", 7, linespacing=1.2)
# lower panels
rbox(.06, .06, 3.86, 1.44, "white", ec="#8A8A8A", lw=.8, r=.06, z=1); rbox(4.04, .06, 3.09, 1.44, "white", ec="#8A8A8A", lw=.8, r=.06, z=1)
txt(.16, 1.35, "Inside each head", 9, ha="left", w="bold"); txt(4.14, 1.35, "What changes in YOLOv10n", 9, ha="left", w="bold")
def chain(y, items, out):
    x = .72
    for s, wd, key in items:
        rbox(x, y-.17, wd, .34, C[key]); txt(x+wd/2, y, s, linespacing=1.1); line([(x-.13, y), (x, y)]); x += wd+.13
    line([(x-.13, y), (x+.02, y)]); txt(x+.05, y, out, ha="left", linespacing=1.1)
FY = .69
chain(.97, [("Conv\n3×3", .9, "Conv"), ("Conv\n3×3", .9, "Conv"), ("Conv2d\n1×1", .6, "Concat")], "box\n(4)")
chain(.42, [("DWConv 3×3\nConv 1×1", .9, "Conv"), ("DWConv 3×3\nConv 1×1", .9, "Conv"), ("Conv2d\n1×1", .6, "Concat")], "class\n(10)")
rbox(.16, FY-.15, .3, .3, "#FFF4CC"); txt(.31, FY, "P$_i$", 8)
line([(.46, FY), (.59, FY)], arrow=False); line([(.59, .42), (.59, .97)], arrow=False)
rows = [("C3k2", "C3k2", "C2f", ""), ("C3k2", "C3k2", "C2fCIB", "last neck block"), ("Conv", "Conv", "SCDown", "backbone P4, P5; neck P5"), ("C2PSA", "C2PSA", "PSA", ""), (None, "4 values", "4 × 16 (DFL)", "box output")]
for j, (key, a, b, note) in enumerate(rows):
    y = 1.12 - j*.222
    for x, s, wd in ((4.14, a, .56), (4.87, b, .78)): rbox(x, y-.088, wd, .176, C.get(key, "white"), lw=.7, r=.03); txt(x+wd/2, y-.006, s)
    line([(4.70, y), (4.87, y)]); txt(5.72, y, note, ha="left")
fig.savefig(OUT, dpi=400)
