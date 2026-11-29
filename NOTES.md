# Notas de execução — AlexNet + TrashNet

## Setup

```bash
bash scripts/setup.sh          # cria .venv e instala deps CPU-only
source .venv/bin/activate
```

## Rodar

```bash
# smoke test (~5 min): 3 épocas, 300 imagens, artefatos em results/quick/
python -m src.pipeline --quick

# experimento completo (todas as 5 variantes, ~2–3 h em CPU)
python -m src.pipeline
```

O pipeline é retomável: se `results/metrics/<tag>.json` já existir, a etapa
correspondente é pulada. Para refazer tudo, apague `results/`.

## Dataset

`src/data.py` tenta `kagglehub.dataset_download("garythung/trashnet")`.
A API do Kaggle passou a exigir autenticação mesmo para datasets públicos
(HTTP 403 sem `~/.kaggle/kaggle.json`), então há **fallback automático** para o
mirror oficial do mesmo `dataset-resized.zip` no Hugging Face
(`garythung/trashnet`). O arquivo fica em `data/` (ignorado pelo git).

Split estratificado 70/15/15 (seed 42) é persistido em
`results/splits.json` (ou `results/quick/splits.json`) para reprodutibilidade.

## Experimentos

| tag | modo | épocas | lr |
|---|---|---|---|
| frozen | features congeladas, só classifier treina | 8 | 1e-3 |
| finetune | features[10:] + classifier | 10 | 1e-3 (head) / 1e-4 (features) |
| scratch | do zero | 15 | 1e-4 |
| scratch_nodropout | do zero, Dropout p=0 | 15 | 1e-4 |
| scratch_batchnorm | do zero, BatchNorm após cada ReLU | 15 | 1e-4 |

O melhor entre frozen/finetune/scratch (por F1-macro no teste) recebe as
análises de robustez e interpretabilidade.

## Estrutura de resultados

```
results/
├── splits.json
├── checkpoints/<tag>.pt          # melhor checkpoint por val acc (ignorado no git)
├── logs/<tag>.json               # histórico por época + tempo de treino
├── metrics/
│   ├── <tag>.json                # acc, f1_macro, params, tempo, per-class
│   ├── confusion_<tag>.csv
│   ├── robustness.json / .csv
│   └── summary.csv               # tabela comparativa final
└── figures/
    ├── curves_<tag>.png
    ├── confusion_<tag>.png
    ├── robustness.png
    └── interp/                   # filtros, ativações, Grad-CAM, t-SNE
```

## Tempo estimado (CPU, 12 threads)

- `--quick`: ~5 min (medido: 4.8 min).
- Completo: ~2–3 h (dominado pelos 3 modelos do zero com 15 épocas,
  ~110 s/época no train split de ~1770 imagens).
- Interpretabilidade (t-SNE incluso): ~1–2 min.

## Artefatos de interpretabilidade

- `filters_conv1.png`: 64 kernels 11×11 da primeira conv.
- `activations_layer{0,3,6,8}_classe<N>.png`: 16 canais por camada + original.
- `gradcam_classe<N>.png`: Grad-CAM manual na última conv (features[10]).
- `tsne_features.png`: t-SNE 2D das features 4096-d (classifier[5]).
