#!/usr/bin/env python3
"""Build editable 16:9 Google Slides-ready presentation with python-pptx."""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "apresentacao.pptx"
FOREST = "1B5E20"
SLATE = "37474F"
PAPER = "FAFAF7"
MIST = "EEF1EC"
AMBER = "F9A825"
MUTED = "68756D"
WHITE = "FFFFFF"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
blank = prs.slide_layouts[6]


def rgb(value):
    return RGBColor.from_string(value)


def rect(slide, x, y, w, h, fill, radius=False, line=None, lw=0.7):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line or fill); shape.line.width = Pt(lw)
    if radius:
        try: shape.adjustments[0] = 0.08
        except (IndexError, TypeError): pass
    return shape


def textbox(slide, text, x, y, w, h, size=18, color=SLATE, bold=False,
            font="Calibri", align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
            margin=0.05, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    for idx, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line; p.alignment = align
        p.space_after = Pt(3)
        for run in p.runs:
            run.font.name = font; run.font.size = Pt(size)
            run.font.bold = bold; run.font.italic = italic
            run.font.color.rgb = rgb(color)
    return box


def rich_lines(slide, lines, x, y, w, size=20, gap=0.74):
    for i, line in enumerate(lines):
        cy = y + i * gap
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(cy + .19), Inches(.10), Inches(.10))
        dot.fill.solid(); dot.fill.fore_color.rgb = rgb(FOREST); dot.line.color.rgb = rgb(FOREST)
        textbox(slide, line, x + .26, cy, w - .26, gap - .05, size=size, color=SLATE, valign=MSO_ANCHOR.TOP)


def base(title=None, number=1, plain=False):
    s = prs.slides.add_slide(blank)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(PAPER)
    if not plain:
        # Header accent and consistent title hierarchy.
        rect(s, 0, 0, W, .12, FOREST)
        if title:
            textbox(s, title, .62, .34, 11.9, .58, size=29, color=FOREST, bold=True)
            rect(s, .64, 1.02, .56, .045, AMBER)
            rect(s, 1.20, 1.02, 11.45, .018, MIST)
        rect(s, .52, 7.13, 12.28, .018, MIST)
        textbox(s, "♻  Trabalho Final · Visão Computacional", .58, 7.16, 7.1, .23, size=9, color=MUTED)
        textbox(s, f"{number:02d}  /  13", 11.52, 7.15, 1.1, .23, size=9, color=MUTED, align=PP_ALIGN.RIGHT)
        rect(s, .52, 7.46, 12.28, .04, MIST)
        rect(s, .52, 7.46, 12.28 * number / 13, .04, FOREST)
    return s


def image_or_placeholder(slide, name, x, y, w, h, label="figuras geradas pelos experimentos"):
    path = ROOT / name
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    else:
        rect(slide, x, y, w, h, MIST, radius=True, line="D7DDD6", lw=1)
        textbox(slide, "FIGURA EM PREPARAÇÃO", x + .2, y + h * .33, w - .4, .35,
                size=13, color=SLATE, bold=True, align=PP_ALIGN.CENTER)
        textbox(slide, label, x + .2, y + h * .49, w - .4, .46, size=11,
                color=MUTED, align=PP_ALIGN.CENTER)
        textbox(slide, name, x + .2, y + h * .70, w - .4, .3, size=9,
                color=MUTED, align=PP_ALIGN.CENTER)


def recycle_arrows(slide, cx, cy, radius=.26, color=FOREST, line_width=2.5):
    """Three native bent arrows around a triangle as an editable recycle mark."""
    # Open arcs and triangle arrowheads; every component remains a PPT shape.
    arcs = [((cx-radius, cy-radius*.9, cx+radius, cy+radius*.75), 205, 320),
            ((cx-radius*.5, cy-radius*.35, cx+radius*1.25, cy+radius*1.2), 325, 80),
            ((cx-radius*1.25, cy-radius*.35, cx+radius*.5, cy+radius*1.2), 85, 200)]
    for (x1, y1, x2, y2), start, end in arcs:
        # Use a short chain of editable line segments for each curved side.
        import math
        pts = []
        for j in range(11):
            a = math.radians(start + (end-start)*j/10)
            pts.append((cx + radius*math.cos(a), cy + radius*math.sin(a)))
        for p0, p1 in zip(pts, pts[1:]):
            ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                Inches(p0[0]), Inches(p0[1]), Inches(p1[0]), Inches(p1[1]))
            ln.line.color.rgb = rgb(color); ln.line.width = Pt(line_width)
        ex, ey = pts[-1]
        tri = slide.shapes.add_shape(MSO_SHAPE.ISOSCELES_TRIANGLE,
            Inches(ex-.075), Inches(ey-.075), Inches(.15), Inches(.15))
        tri.fill.solid(); tri.fill.fore_color.rgb = rgb(color)
        tri.line.color.rgb = rgb(color)
        # Rotate arrow tip to follow the tangent direction at the arc endpoint.
        tri.rotation = end + 90


def motivation_scene(slide, x, y, w, h):
    """Flat recycling-line vignette constructed entirely from native shapes."""
    rect(slide, x, y, w, h, MIST, radius=True, line="D7DDD6", lw=1)
    # Faint field and scene label
    textbox(slide, "TRIAGEM PARA RECICLAGEM", x+.24, y+.16, w-.48, .27,
            size=10, color=MUTED, bold=True, align=PP_ALIGN.CENTER)
    # Recycling loop mark as stylized three-arrow native motif.
    recycle_arrows(slide, x+w*.50, y+h*.40, radius=.31, color=FOREST, line_width=3)
    # Conveyor belt spanning the lower portion.
    belt_y = y+h*.72
    rect(slide, x+.32, belt_y, w-.64, .36, SLATE, radius=True, line=SLATE)
    rect(slide, x+.46, belt_y+.08, w-.92, .055, "687A7F")
    # Four distinctly colored collection bins with simple lid and label band.
    bins = [("PAPEL", "C7A269"), ("VIDRO", "6F9E83"),
            ("PLÁSTICO", "8AA5A1"), ("METAL", "89949A")]
    gap = .16
    bw = (w-1.08-3*gap)/4
    bx0 = x+.54
    for i, (label, fill) in enumerate(bins):
        bx = bx0 + i*(bw+gap)
        rect(slide, bx, belt_y-.84, bw, .77, fill, radius=True, line=SLATE, lw=.8)
        rect(slide, bx-.045, belt_y-.91, bw+.09, .13, FOREST, radius=True, line=FOREST)
        rect(slide, bx+.09, belt_y-.57, bw-.18, .07, PAPER, radius=True, line=PAPER)
        textbox(slide, label, bx+.035, belt_y-.42, bw-.07, .24, size=8,
                color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    # Amber sorting indicators and small rollers add structure without visual clutter.
    rect(slide, x+w-.52, belt_y-.07, .15, .5, AMBER, radius=True, line=AMBER)
    for i in range(7):
        dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x+.54+i*.58), Inches(belt_y+.17), Inches(.055), Inches(.055))
        dot.fill.solid(); dot.fill.fore_color.rgb = rgb("D7DDD6"); dot.line.color.rgb = rgb("D7DDD6")


def table(slide, x, y, widths, rows, row_h=.55, font_size=15):
    total = sum(widths)
    for ri, row in enumerate(rows):
        yy = y + ri * row_h
        bg = FOREST if ri == 0 else (MIST if ri % 2 else PAPER)
        rect(slide, x, yy, total, row_h, bg, radius=(ri == 0), line=bg)
        xx = x
        for ci, cell in enumerate(row):
            textbox(slide, cell, xx + .08, yy + .015, widths[ci] - .16, row_h - .03,
                    size=font_size, color=WHITE if ri == 0 else SLATE,
                    bold=(ri == 0), align=PP_ALIGN.LEFT)
            xx += widths[ci]


# 1 — Title
s = base(number=1, plain=True)
rect(s, 0, 0, 2.63, H, FOREST)
rect(s, 2.63, 0, .10, H, AMBER)
rect(s, 2.73, 0, W - 2.73, H, MIST)
icon = ROOT / "assets/recycle_icon.png"
if icon.exists():
    # The downloaded Wikimedia PNG has an opaque white background; keep it on a white tile.
    rect(s, .53, 2.50, 1.55, 1.55, PAPER, radius=True, line=PAPER)
    s.shapes.add_picture(str(icon), Inches(.67), Inches(2.64), width=Inches(1.27), height=Inches(1.27))
else:
    textbox(s, "♻", .62, 2.53, 1.4, 1.2, size=58, color=WHITE, align=PP_ALIGN.CENTER)
textbox(s, "TRABALHO FINAL · VISÃO COMPUTACIONAL", 3.45, 1.05, 8.9, .35, size=14, color=AMBER, bold=True)
textbox(s, "Estudo Experimental da AlexNet\nna Classificação de Lixo Reciclável", 3.42, 1.57, 9.1, 1.48, size=32, color=FOREST, bold=True)
textbox(s, "Trabalho Final — Visão Computacional", 3.45, 3.20, 8.5, .45, size=21, color=SLATE)
textbox(s, "Gustavo Gabriel Ripka  ·  Arthur Barreto Godoi  ·  Bruno Vila Lobos", 3.45, 4.15, 8.8, .46, size=16, color=SLATE)
textbox(s, "Departamento de Informática\nUniversidade Federal do Paraná — UFPR", 3.45, 4.75, 7.8, .68, size=14, color=MUTED)
textbox(s, "Dezembro de 2026", 3.45, 5.68, 6.0, .35, size=14, color=MUTED)

# 2 — Motivation
s = base("Motivação", 2)
rich_lines(s, ["Triagem manual de recicláveis: lenta, cara e sujeita a erro",
               "Classificação automática em esteiras → mais recuperação de recicláveis, menos contaminação",
               "2012: AlexNet vence a ImageNet e inaugura a era das CNNs profundas"], .72, 1.42, 6.25, 18, .82)
motivation_scene(s, 7.35, 1.43, 5.15, 2.78)
rect(s, .72, 4.75, 11.8, 1.65, MIST, radius=True, line="D7DDD6")
rect(s, .72, 4.75, .09, 1.65, FOREST)
textbox(s, "PERGUNTA CENTRAL", 1.02, 4.98, 2.7, .3, size=12, color=FOREST, bold=True)
textbox(s, "Em uma base pequena (TrashNet), treinar a AlexNet do zero vale a pena\ncomparado a reaproveitar pesos da ImageNet?", 1.02, 5.34, 10.7, .78, size=20, color=SLATE)

# 3 — Objective / scope
s = base("Objetivo e escopo", 3)
rich_lines(s, ["Estudo experimental da AlexNet na classificação de resíduos (6 classes)",
               "3 estratégias de treinamento: do zero, congelado (transfer learning), fine-tuning parcial",
               "Ablação: dropout × batch normalization",
               "Robustez: ruído, desfoque, rotação, iluminação, oclusão",
               "Interpretação: filtros, mapas de ativação, Grad-CAM, t-SNE"], .86, 1.48, 11.6, 20, .90)

# 4 — Dataset
s = base("Dataset: TrashNet", 4)
rich_lines(s, ["≈ 2.500 imagens, fundo de tabuleiro branco",
               "6 classes: cardboard, glass, metal, paper, plastic, trash",
               "Desbalanceado → F1-macro como métrica primária",
               "Split estratificado 70/15/15 (semente fixa)"], .76, 1.48, 5.65, 18, .91)
image_or_placeholder(s, "dataset_examples.png", 6.82, 1.47, 5.65, 4.4)

# 5 — Architecture with native editable shapes
s = base("Arquitetura: AlexNet", 5)
nodes = [
    ("Entrada\n224×224×3", .65, 1.32, 1.15, .83, MIST, FOREST),
    ("Conv 1\nReLU + pool", 2.04, 1.32, 1.15, .83, MIST, FOREST),
    ("Conv 2\nReLU + pool", 3.43, 1.32, 1.15, .83, MIST, FOREST),
    ("Conv 3\nReLU", 4.82, 1.32, 1.05, .83, MIST, FOREST),
    ("Conv 4\nReLU", 6.12, 1.32, 1.05, .83, MIST, FOREST),
    ("Conv 5\nReLU + pool", 7.42, 1.32, 1.15, .83, MIST, FOREST),
    ("FC\n4096", 8.82, 1.39, .95, .69, "FFFFFF", SLATE),
    ("FC\n4096", 10.02, 1.39, .95, .69, "FFFFFF", SLATE),
    ("FC\n6", 11.22, 1.39, .78, .69, "FFFFFF", SLATE),
    ("6 classes", 12.22, 1.45, .86, .57, MIST, FOREST),
]
for text, x, y, w, h, fill, edge in nodes:
    sh = rect(s, x, y, w, h, fill, radius=True, line=edge, lw=1.2)
    tf = sh.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(.04); tf.margin_top = tf.margin_bottom = Inches(.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.text = text; p.alignment = PP_ALIGN.CENTER
    for r in p.runs:
        r.font.name = "Calibri"; r.font.size = Pt(11); r.font.bold = True; r.font.color.rgb = rgb(SLATE)
for i in range(len(nodes)-1):
    a = nodes[i]; b = nodes[i+1]
    line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(a[1]+a[3]), Inches(1.75), Inches(b[1]), Inches(1.75))
    line.line.color.rgb = rgb(MUTED); line.line.width = Pt(1.5); line.line.end_arrowhead = True
# Group labels / legend
rect(s, 1.92, 2.48, 6.85, .45, MIST, radius=True, line=FOREST, lw=1)
textbox(s, "FEATURES · 5 BLOCOS CONVOLUCIONAIS", 2.02, 2.51, 6.65, .36, size=12, color=FOREST, bold=True, align=PP_ALIGN.CENTER)
rect(s, 8.72, 2.48, 3.30, .45, PAPER, radius=True, line=SLATE, lw=1)
textbox(s, "CLASSIFIER · 3 CAMADAS DENSAS", 8.82, 2.51, 3.10, .36, size=11, color=SLATE, bold=True, align=PP_ALIGN.CENTER)
rect(s, .88, 3.28, .26, .22, MIST, radius=True, line=FOREST)
textbox(s, "features", 1.20, 3.23, 1.05, .3, size=11, color=SLATE)
rect(s, 2.35, 3.28, .26, .22, PAPER, radius=True, line=SLATE)
textbox(s, "classifier", 2.67, 3.23, 1.25, .3, size=11, color=SLATE)
rich_lines(s, ["Aprox. 61 M de parâmetros, entrada 224 × 224 × 3",
               "Saída adaptada: última densa com 6 classes"], .9, 4.28, 11.1, 18, .78)

# 6 — Training strategies
s = base("Estratégias de treinamento", 6)
table(s, .78, 1.50, [2.1, 2.5, 6.65], [
    ["Tag", "Pesos iniciais", "Treinável"],
    ["frozen", "ImageNet", "só o classificador"],
    ["finetune", "ImageNet", "último bloco conv + classificador (lr 10× menor)"],
    ["scratch", "aleatório", "rede inteira"],
], row_h=.62, font_size=15)
rich_lines(s, ["Hipótese (Yosinski et al., 2014): primeiras camadas são genéricas e transferem entre tarefas",
               "Adam, mini-batches de 32, early stopping (paciência 4)"], .88, 4.45, 11.5, 18, .88)

# 7 — Results table + placeholder
s = base("Resultados: comparação das estratégias", 7)
table(s, .78, 1.68, [2.25, 2.05, 2.1], [
    ["Tag", "Acc (%)", "F1-macro"], ["frozen", "XX,X", "X,XXX"],
    ["finetune", "XX,X", "X,XXX"], ["scratch", "XX,X", "X,XXX"]
], row_h=.70, font_size=16)
image_or_placeholder(s, "results/figures/curves_comparison.png", 7.55, 1.54, 4.95, 4.18)

# 8 — Confusion matrix
s = base("Resultados: erro por classe", 8)
image_or_placeholder(s, "results/figures/confusion_best.png", 2.25, 1.42, 8.85, 4.85)
# TODO: comentário principal (classes confundidas, ex. paper x cardboard)

# 9 — Ablation
s = base("Ablação", 9)
rich_lines(s, ["scratch_nodropout: remover dropout → XX,X% (efeito no overfitting?)",
               "scratch_batchnorm: inserir batch norm → XX,X% (convergência mais rápida?)"], .88, 1.65, 11.7, 20, 1.10)
# TODO: conclusão da ablação em uma frase

# 10 — Robustness
s = base("Robustez", 10)
image_or_placeholder(s, "results/figures/robustness_table.png", 2.15, 1.48, 9.0, 4.75)
# TODO: perturbação mais crítica; oclusão x iluminação

# 11 — Interpretation gallery
s = base("Interpretação: o que a rede olha?", 11)
gallery = [("results/figures/interp/filters.png", "Filtros 1ª conv"),
           ("results/figures/interp/grad_cam_1.png", "Grad-CAM"),
           ("results/figures/interp/tsne.png", "t-SNE")]
for i, (path, caption) in enumerate(gallery):
    x = .65 + i * 4.22
    image_or_placeholder(s, path, x, 1.58, 3.82, 3.72)
    textbox(s, caption, x, 5.43, 3.82, .35, size=13, color=SLATE, bold=True, align=PP_ALIGN.CENTER)
# TODO: comentário ligando ativações às confusões

# 12 — Conclusions
s = base("Conclusões", 12)
# TODO: preencher com resultados finais
rich_lines(s, ["Transfer learning supera o treino do zero em base pequena",
               "Dropout foi essencial; batch norm acelera mas não compensa dados",
               "Modelo é estável a iluminação, sensível a oclusão central",
               "Grad-CAM mostra foco na textura do material, não no fundo"], .86, 1.48, 11.75, 19, .91)
textbox(s, "Código e resultados: github.com/gg-gustavo/tf-alexnet-trashnet", .95, 5.72, 11.3, .42, size=15, color=FOREST, bold=True, align=PP_ALIGN.CENTER)

# 13 — References
s = base("Referências", 13)
rich_lines(s, ["Krizhevsky, Sutskever, Hinton. ImageNet Classification with Deep CNNs. NIPS 2012.",
               "Simonyan, Zisserman. Very Deep Convolutional Networks (VGG). ICLR 2015.",
               "Yang, Thung. Classification of Trash for Recyclability Status. Stanford CS229, 2016.",
               "Yosinski et al. How Transferable Are Features in Deep Neural Networks? NIPS 2014.",
               "Selvaraju et al. Grad-CAM. ICCV 2017.",
               "van der Maaten, Hinton. Visualizing Data using t-SNE. JMLR 2008."], .78, 1.40, 11.95, 15, .76)

prs.save(OUT)
print(f"Wrote {OUT} ({len(prs.slides)} slides)")
