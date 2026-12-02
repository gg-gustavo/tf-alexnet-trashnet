#!/usr/bin/env python3
"""Preenche report/numeros.tex e report/tabelas/robustez.tex a partir dos
artefatos do pipeline (results/metrics/). Formato numérico pt-BR (vírgula)."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "metrics"
RPT = ROOT / "report"

def pt(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")

def pt3(x):
    return f"{x:.3f}".replace(".", ",")

def load(tag):
    d = json.loads((M / f"{tag}.json").read_text())
    return d

summary = {}
with (M / "summary.csv").open() as f:
    for row in csv.DictReader(f):
        summary[row["tag"]] = row

def fmt_time(s):
    s = float(s)
    if s >= 60:
        return f"{s/60:.0f} min".replace(".", ",")
    return f"{s:.0f} s"

def params_trainable_M(tag):
    p = float(summary[tag]["params_trainable_M"])
    return f"{p:.1f}".replace(".", ",")

lines = []
def add(cmd, val):
    lines.append(f"\\newcommand{{\\{cmd}}}{{{val}}}")

# Resultados por tag
lines.append("% Números do experimento — GERADO por scripts/fill_report.py; não editar à mão")
best_tag, best_f1 = None, -1
for tag, label in [("frozen", "Frozen"), ("finetune", "Finetune"), ("scratch", "Scratch")]:
    row = summary[tag]
    acc, f1 = float(row["test_acc"]) * 100, float(row["f1_macro"])
    add(f"Res{label}Acc", pt(acc))
    add(f"Res{label}Fone", pt3(f1))
    add(f"Res{label}Time", fmt_time(row["train_time_s"]))
    if label == "Frozen":
        add("ResFrozenParams", params_trainable_M(tag))
    if f1 > best_f1:
        best_tag, best_f1 = tag, f1

add("ResScratchNoDropAcc", pt(float(summary["scratch_nodropout"]["test_acc"]) * 100))
add("ResScratchBNAcc", pt(float(summary["scratch_batchnorm"]["test_acc"]) * 100))
add("ResBestTag", f"\\texttt{{{best_tag}}}")
add("ResBestAcc", pt(float(summary[best_tag]["test_acc"]) * 100))
add("ResBestFone", pt3(best_f1))

(RPT / "numeros.tex").write_text("\n".join(lines) + "\n")
print(f"numeros.tex ok — melhor modelo: {best_tag} (F1 {best_f1:.3f})")

# Tabela de robustez
rob = []
with (M / "robustness.csv").open() as f:
    for row in csv.DictReader(f):
        rob.append(row)

def row_tex(name, tag_like):
    for r in rob:
        if r["perturbacao"].strip() == name:
            return f"{name.replace('%', '\\%').replace('×', '$\\\\times$')} & {pt(float(r['acc'])*100)} & {pt(float(r['delta_acc'])*100)} \\\\"
    return None

# gera linhas na ordem do relatório, casando pelo texto da coluna perturbacao
order = []
for r in rob:
    acc = pt(float(r["acc"]) * 100)
    delta = pt(float(r["delta_acc"]) * 100)
    order.append((r["perturbacao"].strip(), acc, delta))

body = []
for name, acc, delta in order:
    if name == "sem perturbação":
        body.append(f"sem perturbação & {acc} & -- \\\\")
    else:
        nm = name.replace("%", "\\%").replace("×", "$\\times$").replace("σ", "$\\sigma$")
        body.append(f"{nm} & {acc} & {delta} \\\\")

table = """% GERADO por scripts/fill_report.py; não editar à mão
\\begin{tabular}{@{}lcc@{}}
\\toprule
\\textbf{Perturbação} & \\textbf{Acurácia (\\%)} & \\textbf{$\\Delta$ acurácia (p.p.)} \\\\
\\midrule
""" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n"
(RPT / "tabelas" / "robustez.tex").write_text(table)
print(f"tabelas/robustez.tex ok — {len(order)} linhas")
