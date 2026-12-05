# Spanish chat model (Tiny Chat)

A 47M-parameter Spanish chat model trained from scratch on one laptop GPU: general Spanish pretraining, then supervised fine-tuning (SFT) on multi-turn conversations, served through a terminal chat and a local web UI.

<p align="center">
  <img src="assets/screenshots/tiny-chat-home-dark.png" width="49%" alt="Tiny Chat home screen in dark theme: animated orb, greeting, message box and suggestion cards">
  <img src="assets/screenshots/tiny-chat-conversation-light.png" width="49%" alt="Tiny Chat in light theme: a two-turn Spanish conversation with the real 47M model">
</p>
<p align="center"><em>Home screen (dark theme) · Real conversation with the 47M model (light theme)</em></p>

> Built on [FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) (MIT). See [Original project](#original-project).

**Data and licenses**

| Source | Used for | License |
|---|---|---|
| [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `spa_Latn` (streamed slice) | pretraining | ODC-By |
| [somosnlp/wikihow_es](https://huggingface.co/datasets/somosnlp/wikihow_es) | pretraining + SFT how-to Q&A | CC BY-NC-SA 3.0 (**non-commercial**) |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Spanish threads) | SFT conversations | Apache-2.0 |
| [three.js](https://threejs.org/) (vendored in `web/vendor/three`) | web UI orb | MIT |

Because of WikiHow's license, the trained weights are for non-commercial use.

**Requirements**: Python 3.12, a CUDA GPU with ~8 GB VRAM, and `pip install -r requirements.txt` inside a virtual environment.

### Demo (Windows PowerShell, from the repo root)

```powershell
. .\scripts\env.ps1                                              # 0. env vars + `llm` = repo Python
llm scripts\prepare_chat_pretrain_data.py                        # 1. corpus + tokenizer (~10 min)
llm scripts\pretrain_base.py --config configs\chat\pretrain.json # 2. pretrain base model (~100 min)
llm scripts\prepare_chat_sft_data.py                             # 3. SFT conversations (~1 min)
llm scripts\train_sft.py --config configs\chat\sft.json          # 4. chat fine-tuning (~15 min)
llm scripts\chat_cli.py                                          # 5a. chat in the terminal
llm web\server.py                                                # 5b. web chat at http://127.0.0.1:8000
```

0. `scripts\env.ps1` sets `PYTHONUTF8`, `PYTHONPATH` and `HF_HOME` (`data\hf_cache`) and defines `llm`, which runs the resolved interpreter: `$env:LLM_PYTHON`, else `scripts\env.local.ps1` (machine-local, git-ignored; copy `scripts\env.local.example.ps1`), else `.venv\Scripts\python.exe`, else `python`. If PowerShell refuses to run scripts, allow local scripts once with `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (or only for the current window: `Set-ExecutionPolicy -Scope Process Bypass`).
1. Streams a FineWeb-2 slice, adds WikiHow articles (5% held out), trains a 16k byte-level BPE with chat special tokens, writes train/dev HDF5 under `data\`.
2. Pretrains the base model (14,000 steps, ~229M tokens) into `data\ckpts\chat_base.pt`; resumable.
3. Builds the SFT set: oasst2 Spanish threads + templated WikiHow Q&A, loss on assistant tokens only.
4. Fine-tunes the base model into `data\ckpts\chat_sft.pt`.
5. Both chat front-ends load `data\ckpts\chat_sft.pt` by default; the web UI keeps conversations in the browser (`llm web\server.py --stub` runs the UI without a model).

Timings measured on an RTX 5060 Laptop GPU (8 GB).

### Results

| Model | Params | Steps | Dev loss |
|---|---|---|---|
| Base (pretrain) | 47M | 14,000 | ~2.95 |
| Chat (SFT) | 47M | 2,000 | 2.09 |

**Limitations**: the model writes fluent Spanish, follows the chat format (takes turns, stops at end of turn, answers how-to questions with step lists), but at this scale its content is often wrong or hallucinated. Treat it as a demo of the pipeline, not a source of facts.

**Scaling up**: the code does not change. Increase the model size in `configs\chat\base.json` (`n_embed`, `n_head`, `n_blocks`, `context_length`), and the data and steps in `configs\chat\pretrain.json` / `configs\chat\sft.json` (plus `--fineweb_tokens` in step 1).

### Pretrained weights

The trained chat model is published on Hugging Face: [`SebastianMD/tiny-chat-es`](https://huggingface.co/SebastianMD/tiny-chat-es) (CC BY-NC-SA 3.0, non-commercial). Use it without training anything:

```powershell
hf download SebastianMD/tiny-chat-es --local-dir data\hf_export
llm scripts\chat_cli.py --ckpt data\hf_export   # or: llm web\server.py --ckpt data\hf_export
```

To export your own checkpoint in the same format (`model.safetensors` + `config.json` + `chat_bpe.json` + model card), run `llm scripts\export_hf.py` (writes `data\hf_export`, verifies identical logits and scans for personal paths).

### Project map

| Stage | Files |
|---|---|
| Pretraining data + tokenizer | `scripts/prepare_chat_pretrain_data.py`, `scripts/chat_text.py` |
| Model (RMSNorm, SwiGLU, RoPE, SDPA, tied embeddings) | `src/models/transformer.py` (+ `src/models/*`) |
| Pretraining | `scripts/pretrain_base.py`, `configs/chat/base.json`, `configs/chat/pretrain.json` |
| Chat format + loss mask | `src/post_training/chat_format.py` |
| SFT data + training | `scripts/prepare_chat_sft_data.py`, `scripts/train_sft.py`, `configs/chat/sft.json` |
| Terminal chat | `scripts/chat_cli.py` |
| Web chat | `web/server.py`, `web/index.html`, `web/app.js`, `web/orb3d.js` |
| PowerShell env | `scripts/env.ps1`, `scripts/env.local.example.ps1` |

---

## Alignment (advanced, optional)

This repository also keeps the original project's alignment and post-training code, for anyone with a bigger machine who wants to go further:

| Stage | Files |
|---|---|
| Base pretraining (Pile, ~400M) | `scripts/prepare_pretrain_data.py`, `scripts/pretrain_base.py`, `configs/base.json`, `configs/pretrain.json` |
| SFT (original English pipeline) | `scripts/prepare_sft_data.py`, `scripts/train_sft.py`, `src/post_training/sft.py`, `src/post_training/chat_template.py` |
| Reward model | `scripts/prepare_preference_data.py`, `scripts/train_reward.py`, `src/post_training/reward_model.py`, `src/post_training/reward_train.py` |
| DPO / ORPO / KTO | `scripts/train_dpo.py`, `src/post_training/dpo.py` |
| PPO | `scripts/prepare_rl_prompts.py`, `scripts/train_ppo.py`, `src/post_training/ppo.py`, `src/post_training/value_head.py`, `src/post_training/rollout.py` |
| GRPO / RLVR | `scripts/train_grpo.py`, `src/post_training/grpo.py`, `src/post_training/rewards/` |
| Evaluation + chat | `scripts/eval_post_training.py`, `scripts/chat.py`, `scripts/run_posttraining.sh` |
| Configs | `configs/{base,pretrain,sft,reward,dpo,ppo,grpo}.json`, `configs/smoke/*.json` (tiny, seconds-long runs) |

The full walkthrough is in [POST_TRAINING.md](POST_TRAINING.md) (extra dependencies: `requirements-post.txt`).

**Important**: this code comes from the original English GPT-2 pipeline (tiktoken GPT-2 tokenizer, `<think>`/`<answer>` chat template, GSM8K rewards). It is **not yet adapted** to Tiny Chat's Spanish tokenizer (`chat_bpe.json`) and chat format (`src/post_training/chat_format.py`). The natural next step is DPO on the Spanish ranked replies of [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (pairs of higher- vs lower-ranked answers to the same prompt), starting from `data/ckpts/chat_sft.pt`.

## Original project

This project is a fork of [FareedKhan-dev/train-llm-from-scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) by Fareed Khan: a from-scratch PyTorch Transformer plus a hand-written post-training suite (SFT, reward model, PPO, DPO, GRPO). The model code (`src/models/`), the training utilities and the alignment code above come from it; the Spanish data pipeline, chat format, chat CLI and web UI were added here. See the original repository for its full tutorial and documentation site.

Released under the MIT License; see [LICENSE](LICENSE) (copyright Fareed Khan), which applies to the original code and to the additions in this repository.
