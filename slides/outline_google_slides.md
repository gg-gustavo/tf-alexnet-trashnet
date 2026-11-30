# Slides — conteúdo para a apresentação global (Google Slides)

Link da apresentação global:
https://docs.google.com/presentation/d/1EVsp1xw9HODtIvE6vZXoppaJWiwjffSu5-4Dv1-Cqsg/edit?usp=sharing

## Como inserir (2 opções)
1. **Importar os JPGs**: os arquivos `slides/slide-XX.jpg` são exportações do
   PDF do Beamer; no Google Slides: Slide > Importar slides > (upload dos jpgs)
   — cada jpg vira um slide pronto.
2. **Copiar o texto abaixo** e montar manualmente (mantém o template da turma).

## Estrutura (12 slides)

**S1 — Título**
Estudo Experimental da AlexNet na Classificação de Lixo Reciclável
Trabalho Final — Visão Computacional
Gustavo Gabriel Ripka · Arthur Barreto Godoi · Bruno Vila Lobos
Departamento de Informática, UFPR — início em 24 de novembro de 2026

**S2 — Motivação**
- Triagem manual de recicláveis: lenta, cara, sujeita a erro
- Visão computacional na esteira de triagem → mais reciclagem, menos contaminação
- 2012: AlexNet vence ImageNet → era das CNNs profundas
- Pergunta: em base pequena, treinar do zero ou reaproveitar ImageNet?

**S3 — Objetivo e escopo**
- AlexNet aplicada à classificação de resíduos (6 classes, TrashNet)
- 3 estratégias: do zero / congelado / fine-tuning parcial
- Ablação (dropout, batch norm) + robustez + interpretabilidade

**S4 — Dataset: TrashNet**
- ~2.500 imagens; 6 classes: cardboard, glass, metal, paper, plastic, trash
- Desbalanceado → F1-macro como métrica primária
- Split estratificado 70/15/15, semente fixa
- [inserir figura dataset_examples.png]

**S5 — Arquitetura: AlexNet**
- 5 conv + pooling → 3 densas (4096-4096-6), ~61 M parâmetros
- Entrada 224×224×3; saída adaptada a 6 classes
- Regularização: dropout + augmentation

**S6 — Estratégias de treinamento**
- frozen: ImageNet, só classificador treinável
- finetune: ImageNet, último bloco conv + classificador (lr 10× menor)
- scratch: aleatório, rede inteira
- Hipótese: primeiras camadas são genéricas e transferem (Yosinski 2014)

**S7 — Resultados: comparação**
- Tabela acc/F1-macro das 3 estratégias + curvas de treino
- [preencher números após treino; ver report/numeros.tex]

**S8 — Erro por classe**
- Matriz de confusão do melhor modelo
- [comentar classes confundidas — esperado paper x cardboard]

**S9 — Ablação**
- Sem dropout: [XX,X]% → efeito no overfitting
- Com batch norm: [XX,X]% → convergência

**S10 — Robustez**
- Ruído, desfoque, rotação, brilho, oclusão central
- [perturbação mais crítica após experimento]

**S11 — Interpretação**
- Filtros 1ª conv / Grad-CAM / t-SNE lado a lado
- [Grad-CAM foca textura do material, não o fundo?]

**S12 — Conclusões + repo**
- [resumo em 3 bullets + link github.com/gg-gustavo/tf-alexnet-trashnet]

## Pendências para preencher após treino
1. Números dos slides S7/S9 (e report/numeros.tex)
2. Comentários dos slides S8/S10/S11
3. Conclusões do S12
