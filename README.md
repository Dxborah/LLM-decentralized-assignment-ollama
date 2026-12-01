# Can LLM Agents Coordinate Without Negotiation?

Code and data for **"Can LLM Agents Coordinate Without Negotiation? Evidence from Decentralized Goal Assignment"** (D. Sinishaw, E. Meriaux, G. Dudek), submitted to the AAAI 2027 Workshop on Multi-Agent Collaboration. Preprint: [arXiv:2611.36814](https://arxiv.org/abs/2611.36814).

This repository extends [Decentralized Multi-Agent Goal Assignment for Path Planning using Large Language Models](https://arxiv.org/abs/2510.23824) (Ismayilov, Meriaux, Wen, Dudek, 2025). In that work, agents on a grid rank goals with an LLM and a fixed rule (lowest agent ID wins) settles every conflict. **We replace that rule with a game the agents play themselves.**

## What we added

- **Game-theoretic conflict resolution** ([`game_theory/`](game_theory/README.md)). When two or more agents want the same goal, each agent independently asks its own copy of the LLM "which agent should take it?", with no communication. Each conflict is a common-interest matching game, so we can measure both whether agents agree and whether their choice is good for the team. After two rounds without agreement, a fair coin decides.
- **Local open-weight models through Ollama** (`core/request.py`), replacing the OpenAI-only backend.
- **A 100-map benchmark** (`game_theory/make_eval_maps.py`): 100 seeded random 20 × 20 worlds with 2–6 agents.
- **Paired controls.** Each model's own goal rankings are replayed with the original rule, so the comparison isolates the conflict method.
- **Prompt variants** for the conflict game (`--prompt-variant`), including variant C, which removes a bias toward whichever agent is listed first.

## Results

100 worlds × 5 trials for seven models (7,500 trials). Mean team finishing time in steps (lower is better); the optimal assignment averages **13.17**.

| Model | Original rule | Our conflict game |
|---|---:|---:|
| Gemma4 E4B | 14.37 | **13.74** |
| Gemma4 12B | 14.06 | **13.78** |
| Phi-4 14B | 15.26 | **14.26** |
| Ministral 3 8B | 16.21 | **14.77** |
| Qwen2.5-VL 7B | 18.13 | **15.37** |
| Llama3.2 3B | 18.16 | **17.07** |
| Llama3.1 8B | 18.26 | **17.36** |

The conflict game beats the rule for every model. Full tables, raw logs and checksums are in [`experiments/c_coin_100x5_20261117/`](experiments/c_coin_100x5_20261117/README.md).

## Quick start

```bash
pip install -r requirements.txt
ollama pull gemma4:12b
export LLM_BACKEND=ollama OLLAMA_MODEL=gemma4:12b   # set both, or rankings go to OpenAI

python -m game_theory.make_eval_maps                # the 100 maps, in configs/eval/
python -m game_theory.eval_game --decider llm  --game matching --prompt-variant C --config-dir configs/eval --yes
python -m game_theory.eval_game --decider rule --game matching --config-dir configs/eval --trials 1 --yes
```

See [`game_theory/RUN_100_MAPS.md`](game_theory/RUN_100_MAPS.md) for the full procedure.

## Layout

```
game_theory/   NEW: conflict games, LLM player, evaluation, map generation
experiments/   NEW: published 100-world benchmark data
core/          Environment, BFS pathfinding, prompts, LLM requests (Ollama added)
agents/        Original heuristic and LLM agents
tasks/         Original evaluation scripts
```

## Credits

Original framework: Murad Ismayilov, Edwin Meriaux, Shuo Wen and Gregory Dudek. Game-theoretic extension: Deborah Sinishaw, Edwin Meriaux and Gregory Dudek. Mobile Robotics Lab, Centre for Intelligent Machines, McGill University. MIT License.
