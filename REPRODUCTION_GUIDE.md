# Guia de Reprodução Local — SeCom (Bloco A: Long-MT-Bench+)

Este guia descreve como executar a reprodução **100% local e sem custos de API** do artigo *SeCom: On Memory Construction and Retrieval for Personalized Conversational Agents* (ICLR 2025, arXiv `2502.05589v3`) no benchmark de conversa longa **Long-MT-Bench+**, otimizada para uma máquina com **NVIDIA RTX 3090 (24 GB VRAM)** e **12 GB de RAM**.

---

## 1. Resumo das Adaptações Feitas para Execução 100% Local

- **Segmentação local:** substituímos o `GPT-4` / `gpt-4o-mini` por **`unsloth/mistral-7b-instruct-v0.3-bnb-4bit`** (modelo público/sem necessidade de `HF_TOKEN`, pré-quantizado em 4-bit NF4), com parser robusto para saídas `<segmentation>` de modelos 7B e registro automático da taxa de sucesso do parse.
- **Denoising local:** mantemos exatamente o modelo do paper (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) com taxa de compressão padrão **`0.75`** (corrigindo o default `0.9` do código original).
- **Retrievers locais:** mantemos **BM25** e **MPNet (`multi-qa-mpnet-base-dot-v1`) + `faiss-cpu`**, com cache do encoder MPNet (corrigindo a recarga por conversa do código original).
- **Geração local:** `Mistral-7B-Instruct-v0.3` quantizado em 4-bit (espelhando a **Tabela 3** do paper), com suporte aos baselines **Zero History** e **Full History**.
- **Métricas 100% locais (sem `GPT4Score`):** `BLEU`, `ROUGE-1`, `ROUGE-2`, `ROUGE-L`, `BERTScore (F1)`, `QA-F1`, `Subspan EM`, `# Turns`, `# Tokens`, além de tempo e pico de RAM/VRAM.
- **Proteção contra OOM nos 12 GB de RAM:** cada etapa (`segment` → `compress` → `retrieve` → `chat` → `evaluate_run`) roda em um **processo Python separado** com *lazy-loading*, liberando totalmente RAM e VRAM antes da etapa seguinte (especialmente antes do `BERTScore`).

---

## 2. Instalação na Máquina do Laboratório (RTX 3090)

```bash
# 1. Clonar ou atualizar o repositório
git pull

# 2. Criar ambiente virtual isolado (Python 3.10 ou 3.11 recomendado)
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3. Instalar PyTorch com suporte CUDA (ajuste cu121/cu124 conforme seu nvidia-smi)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Instalar dependências locais (sem OpenAI e sem faiss-gpu)
pip install -r requirements_local.txt

# 5. Instalar o pacote secom em modo editável (sem reinstalar deps conflitantes como faiss-gpu/vllm)
pip install --no-deps -e .
```

### Verificação rápida da GPU antes de rodar

```bash
python3 -c "import torch, bitsandbytes; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## 3. Como Executar a Reprodução

Todos os comandos abaixo devem ser executados a partir da pasta `experiment/`:

```bash
cd experiment
```

### Passo 1 — Smoke Test (recomendado na 1ª vez: ~3 a 5 minutos)
Roda o pipeline inteiro (download → segmentação → compressão → retrieval → geração → avaliação → tabelas/gráficos) em **apenas 1 conversa** para validar instalação, download dos pesos e consumo de RAM/VRAM:

```bash
bash run_local_block_a.sh --smoke
```

### Passo 2 — Execução Principal (Tabelas 1, 1b, 2, 4 + Gráficos 1, 2, 3 e 5)
Executa todas as 11 conversas do `Long-MT-Bench+` para:
- `Zero History` e `Full History`
- `Turn-Level (k=3)`, `Session-Level (k=1)`, `SeCom (k=1)` com **BM25** e **MPNet** (com denoising `rate=0.75`)
- **Ablação de Denoising (`- Denoise`)** para `SeCom`, `Turn-Level` e `Session-Level` em **BM25** e **MPNet**

```bash
bash run_local_block_a.sh --main-only
```

### Passo 3 — Execução Completa com Sweep de Context Budget (adiciona Tabela 3 + Gráfico 4 = Figura 5 do paper)
Se quiser incluir também as curvas de qualidade vs. orçamento de contexto (`k` variando em BM25 e MPNet):

```bash
bash run_local_block_a.sh --full
```

> **Retomada automática:** se o processo for interrompido por qualquer motivo, basta rodar o mesmo comando novamente. Todos os scripts salvam progresso por `conversation_id` em `.jsonl` e pulam conversas já concluídas.

### Opcional: Acelerar com `vLLM` + AWQ
Caso tenha `vllm` instalado na máquina do laboratório e queira geração em lote mais rápida:

```bash
MODEL_NAME="solidrust/Mistral-7B-Instruct-v0.3-AWQ" LLM_BACKEND="vllm" bash run_local_block_a.sh --main-only
```

---

## 4. Artefatos Gerados para o Relatório

Ao final da execução, tudo estará pronto em `experiment/result/mtbp/report_assets/`:

- `summary_report.md` — Relatório consolidado com todas as tabelas e figuras vinculadas.
- `tables/` (cada tabela exportada em `.md`, `.csv` e `.tex` para LaTeX):
  - `table1_main_results.*` — **Tabela 1:** resultados completos em `Long-MT-Bench+`.
  - `table1b_paper_comparison.*` — **Tabela 1b:** comparação lado a lado com a **Tabela 3 do paper**.
  - `table2_denoising_ablation.*` — **Tabela 2:** ablação de denoising (`+ LLMLingua-2` vs. `- Denoise`) e deltas.
  - `table3_context_budget.*` — **Tabela 3:** sensibilidade ao orçamento de contexto (no modo `--full`).
  - `table4_efficiency.*` — **Tabela 4:** tempos de execução, tokens médios e pico de RAM/VRAM por estágio.
- `figures/` (alta resolução 300 DPI em `.png` e vetorial `.pdf`):
  - `fig1_paper_vs_local.png/.pdf` — Comparação direta Paper (Tabela 3) vs. Reprodução Local.
  - `fig2_granularity_comparison.png/.pdf` — Comparação entre granularidades (`Zero`, `Full`, `Turn`, `Session`, `SeCom`).
  - `fig3_denoising_ablation.png/.pdf` — Impacto do Denoising por compressão.
  - `fig4_context_budget.png/.pdf` — Espelho da **Figura 5** do paper (no modo `--full`).
  - `fig5_quality_vs_tokens.png/.pdf` — Trade-off Qualidade (`ROUGE-L`) vs. `# Tokens` de contexto.

---

## 5. Dicas de Troubleshooting (12 GB RAM)

- Se o `Full History` (~19k tokens) apresentar pressão de memória, reduza o limite de contexto para 16k tokens sem alterar os outros métodos:
  ```bash
  MAX_MODEL_LEN=16384 bash run_local_block_a.sh --main-only
  ```
- Se o `BERTScore` consumir muita RAM/VRAM, reduza o batch size:
  ```bash
  BERTSCORE_BS=8 bash run_local_block_a.sh --main-only
  ```
- Você pode regenerar tabelas e gráficos a qualquer momento (sem re-executar modelos) rodando:
  ```bash
  python3 generate_report_assets.py --eval_dir result/mtbp/eval --result_dir result/mtbp --output_dir result/mtbp/report_assets
  ```
