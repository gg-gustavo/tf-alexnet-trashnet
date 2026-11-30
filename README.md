# Estudo Experimental da AlexNet na Classificação de Lixo Reciclável (TrashNet)

Trabalho Final de Visão Computacional — UFPR.

Objeto de estudo: **AlexNet** aplicada à classificação de resíduos sólidos
recicláveis com o dataset **TrashNet** (6 classes: cardboard, glass, metal,
paper, plastic, trash), comparando três estratégias de treinamento,
estudo de ablação, testes de robustez e interpretação visual.

## Estrutura

```
src/                  # código (dados, modelos, treino, avaliação, interpretação)
scripts/              # setup de dependências
report/               # relatório em LaTeX (IEEEtran) -> PDF
slides/               # apresentação (Beamer -> PDF/JPG) + outline para Google Slides
results/              # métricas, figuras e checkpoints gerados pelos experimentos
```

## Como reproduzir

> **Cronograma**: trabalho iniciado em **24 de novembro de 2026**.

```bash
./scripts/setup.sh          # instala PyTorch CPU + dependências
python -m src.pipeline      # roda todos os experimentos (CPU; horas)
python -m src.pipeline --quick   # smoke test rápido para validar o ambiente
```

Os experimentos são retomáveis: etapas com métrica já salva em
`results/metrics/` são puladas. Configurações, sementes e protocolo estão
descritos no `report/relatorio.tex` (Seção de Metodologia).

## Relatório e slides

- **Relatório (PDF)**: `report/relatorio.pdf` — formato artigo (IEEEtran).
- **Apresentação**: `slides/apresentacao.pdf` + JPGs prontos para importar
  no Google Slides (`slides/outline_google_slides.md`).

## Autores

- Gustavo Gabriel Ripka — GRR20203935
- Arthur Barreto Godoi — GRR20224377
- Bruno Vila Lobos — GRR (a completar)
