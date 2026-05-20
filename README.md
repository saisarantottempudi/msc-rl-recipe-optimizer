# PPO Recipe Optimizer — RL + VAE + RAG + LLM

A Reinforcement Learning project that trains a **PPO agent** to optimise ingredient allocation across weekly production batches — progressively extended with a **Variational Autoencoder (VAE)** for state compression, a **RAG layer (ChromaDB)** for ingredient substitution caching, and three interchangeable **LLM backends** (OpenAI GPT-4o, Anthropic Claude, HuggingFace Llama 3).

Built as coursework for the **Reinforcement Learning** module — MSc Artificial Intelligence and Data Analytics, Loughborough University London (2024–2025).

---

## The Problem

A food production company receives weekly orders for three recipes. Each recipe consumes specific quantities of six ingredients from a shared stock. The agent must decide how many batches of each recipe to produce in a way that:

- **Minimises stock shortages** — penalty for using more than what's available
- **Maximises stock utilisation** — reward for efficient use of existing inventory
- **Avoids early termination** — negative reward if any stock goes below zero

This maps directly to real production planning problems in manufacturing and food industry operations.

---

## Development Progression

The project was built in stages, each adding a layer of complexity:

| Notebook | Stage | Description |
|----------|-------|-------------|
| `01_baseline_recipe_optimizer.ipynb` | Level 1 | Rule-based baseline — no RL. Scales ingredients by order size, checks stock, generates a PDF production report using fpdf. |
| `02_ppo_rl_integration.ipynb` | Level 2 | First PPO agent in a custom `RecipeOptimizationEnv` (Gymnasium). Continuous action space `[0,1]³`, stock-based observation, step/reset logic. |
| `03_ppo_llm_gpt4o.ipynb` | Level 3 | PPO + GPT-4o. LLM called at each step to suggest ingredient substitutions. Reward shaped by substitution quality. |
| `04_llm_comparison_openai.ipynb` | LLM A | OpenAI GPT-4o standalone integration — tests the substitution API in isolation. |
| `05_llm_comparison_anthropic.ipynb` | LLM B | Anthropic Claude 2 integration — same substitution interface, swap the backend. |
| `06_llm_comparison_huggingface.ipynb` | LLM C | HuggingFace Llama 3 (Meta-Llama-3-8B) integration — local or API-hosted inference. |
| `07_ppo_vae_rag_final.ipynb` | Final | Full system: PPO + VAE + RAG + GPT-4o. See below. |

---

## Final Architecture (`07_ppo_vae_rag_final.ipynb`)

```
Weekly Orders (3 recipes × 6 ingredients)
            │
            ▼
┌─────────────────────────────┐
│   RecipeOptimizationEnv     │  Custom Gymnasium environment
│   action: [0,2]³ (batches)  │  Observation: current stock (6 dims)
│   reward: stock utilisation │  Termination: stock ≤ 0
│          - shortage penalty │
└────────────┬────────────────┘
             │  stock state
             ▼
┌────────────────────────────┐
│   VAE (PyTorch)            │  Variational Autoencoder
│   Encoder: 6→128→64→latent │  Compresses stock state into latent space
│   Decoder: latent→64→128→6 │  VAE similarity reward added to PPO reward
│   Loss: BCE + KL divergence│
└────────────┬───────────────┘
             │  latent vector → similarity reward
             ▼
┌────────────────────────────┐
│   PPO Agent (SB3)          │  Stable Baselines3 — MlpPolicy
│   lr=3e-4, n_steps=8192    │  Trained for 2 × 1M timesteps
│   batch=256, ent_coef=0.05 │  Device: Apple Silicon MPS / CPU
└────────────┬───────────────┘
             │  ingredient shortfall detected
             ▼
┌────────────────────────────┐
│   RAG Layer (ChromaDB)     │  Checks cache before calling LLM
│   PersistentClient         │  Stores past substitution responses
│   Collection: substitutions│  Query → retrieve → return if found
└────────────┬───────────────┘
             │  cache miss → call LLM
             ▼
┌────────────────────────────┐
│   LLM (GPT-4o / Claude /   │  Suggests ingredient substitution
│   Llama 3)                 │  Response cached back to ChromaDB
└────────────────────────────┘
```

### Environment Details

| Parameter | Value |
|-----------|-------|
| Action space | `Box([0,2], shape=(3,))` — batch multiplier per recipe |
| Observation space | `Box([0, max_stock], shape=(6,))` — ingredient stock levels |
| Reward | `base_reward + VAE_similarity_reward`, clipped to `[-10, ∞]` |
| Termination | Any stock component ≤ 0 |
| Initial stock | `[38000, 9000, 7000, 60000, 29000, 17000]` |
| Order quantities | `[36, 31, 29]` batches |

### VAE Architecture

| Layer | Sizes |
|-------|-------|
| Encoder | `Linear(6→128) → ReLU → Linear(128→64) → ReLU → Linear(64→latent×2)` |
| Reparameterisation | Samples `z = μ + ε·σ` via the reparameterisation trick |
| Decoder | `Linear(latent→64) → ReLU → Linear(64→128) → ReLU → Linear(128→6) → Tanh` |
| Loss | `BCE reconstruction + KL divergence` |

---

## Results

Training output charts are saved in `assets/` and embedded in the auto-generated PDF reports in `reports/`:

| File | Contents |
|------|----------|
| `assets/reward_trend.png` | PPO reward over 1M training timesteps |
| `assets/action_distribution.png` | Distribution of batch actions across test episodes |
| `reports/PPO_Model_Report.pdf` | Auto-generated report: reward stats + charts (pre-VAE) |
| `reports/PPO_Model_Report_After_VAE.pdf` | Post-VAE integration performance report |

---

## How to Run

```bash
git clone https://github.com/saisarantottempudi/msc-rl-recipe-optimizer.git
cd msc-rl-recipe-optimizer
pip install -r requirements.txt
```

**For notebooks using an LLM**, set your API key as an environment variable before running:
```bash
export OPENAI_API_KEY="your-key-here"         # for 03, 04, 07
export ANTHROPIC_API_KEY="your-key-here"      # for 05
# HuggingFace (06) uses a local pipeline — no key needed for public models
```
Then replace `"YOUR_OPENAI_API_KEY"` in the notebook cell with `os.environ["OPENAI_API_KEY"]`, or set it directly.

Notebooks `01` and `02` require **no API keys** and run fully offline.

> **Apple Silicon note:** The PPO training in notebooks `03` and `07` auto-detects MPS (`torch.backends.mps.is_available()`). On non-Mac hardware it falls back to CPU automatically.

---

## Requirements

```
gymnasium
stable-baselines3
torch
numpy
matplotlib
chromadb
openai          # for notebooks 03, 04, 07
anthropic       # for notebook 05
transformers    # for notebook 06
fpdf
```

---

## Context

Part of MSc coursework — **Reinforcement Learning** module.

**Degree:** MSc Artificial Intelligence and Data Analytics — Loughborough University London (Distinction, 2024–2025)
