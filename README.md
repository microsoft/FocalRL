# Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning

[![arXiv](https://img.shields.io/badge/arXiv-2612.37570-b31b1b?logo=arxiv)](https://arxiv.org/abs/2612.37570) [![Hugging Face Models](https://img.shields.io/badge/Hugging%20Face-Models-ffd21e?logo=huggingface)](https://huggingface.co/XingYing-stack/models?search=FocalRL)

[Overview](#overview) · [Results](#results) · [Data](#data) · [Getting Started](#getting-started) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Deep Research](docs/deep_research.md) · [SWE](docs/swe.md) · [Citation](#citation)

FocalRL is a simple, general credit assignment method for training long-horizon LLM agents with reinforcement learning. It identifies consequential errors in failed trajectories, resumes from the corresponding pre-error states, and trains on short continuations scored against task-specific repair rubrics.

<p align="center">
  <a href="assets/browsecomp_parameter_scaling.pdf"><img src="assets/browsecomp_parameter_scaling.png" width="49%" alt="BrowseComp accuracy versus total model parameters"></a>
  <a href="assets/grpo_vs_horizonfold.pdf"><img src="assets/grpo_vs_horizonfold.png" width="49%" alt="Comparison of baseline, GRPO, and FocalRL across agent benchmarks"></a>
</p>

## Overview

![FocalRL framework: full outcome-scored rollouts and short rubric-scored focal rollouts jointly optimize the policy.](assets/overview.png)

FocalRL addresses the credit assignment problem through **local action repair**:

1. **Collect full trajectories** and score their task outcomes.
2. **Locate consequential errors** in failed trajectories using successful references, and generate repair rubrics.
3. **Restore and branch** from the pre-error state to sample short continuations.
4. **Score local repairs** for avoiding the error and making the specified correction.
5. **Optimize jointly** with full-trajectory outcome rewards and local repair rewards.

### Local repair rewards

| Avoid the identified error | Make the specified correction | Reward |
| --- | --- | ---: |
| No | — | 0 |
| Yes | No | 0.5 |
| Yes | Yes | 1 |

![Local repair case study: repeating an incorrect LinkedIn assumption scores 0, abandoning it scores 0.5, and verifying the correct name origin scores 1.](assets/local-repair.png)

*In this example, the repair rubric rewards the agent for abandoning an incorrect assumption that the network is LinkedIn and verifying the origin of its name. Each continuation spans at most five assistant turns.*

## Results

### Deep Research

Benchmark scores (%) across five benchmarks:

| Model | Parameters | BrowseComp | BrowseComp-ZH | xbench-2505 | xbench-2510 | GAIA-text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DR-Venus | 4B | 29.1 | 37.7 | 74.7 | 40.7 | 64.4 |
| AgentCPM-Explore | 4B | 24.1 | 29.1 | 70.0 | 34.0 | 63.9 |
| ABSeeker | 4B | 37.3 | 39.1 | 77.0 | 46.0 | 81.6 |
| [**FocalRL-4B**](https://huggingface.co/XingYing-stack/FocalRL-4B) | **4B** | **41.3** | **46.1** | **78.0** | **48.0** | **82.5** |
| WebExplorer-8B-RL | 8B | 15.7 | 32.0 | 53.7 | 23.0 | 50.0 |
| MiroThinker-v1.0-8B | 8B | 31.1 | 40.2 | 60.6 | — | 66.4 |
| [**FocalRL-9B**](https://huggingface.co/XingYing-stack/FocalRL-9B) | **9B** | **57.9** | **56.1** | **82.0** | **49.0** | **84.5** |

### Software engineering

Resolved rates (%) with **Qwen3.5-4B**, trained directly from the base model:

| Training | SWE-bench Verified | SWE-bench Lite |
| --- | ---: | ---: |
| Base model | 33.0 | 27.3 |
| GRPO | 39.0 | 31.3 |
| **FocalRL** | **44.0** | **37.7** |

## Data

For Deep Research agents, we construct our training data from [OpenSeeker](https://github.com/PolarSeeker/OpenSeeker) (Du et al., 2026), [RedSearcher](https://github.com/RedSearchAgent/REDSearcher) (Chu et al., 2026), [WebDancer](https://arxiv.org/abs/2505.22648) (Wu et al., 2025), [DeepDive](https://github.com/THUDM/DeepDive) (Lu et al., 2025a), and [WebSailor](https://arxiv.org/abs/2507.02592) (Li et al., 2025). For SWE agents, we use [SWE-Smith](https://github.com/SWE-bench/SWE-smith) (Yang et al., 2025) as the RL training data.

## Getting Started

### Install and run the CPU tests

Use **Python 3.11 or newer** for the local development environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pytest -q
```

The CPU suite covers trajectory collection, error localization, repair scoring, continuation lengths, environment replay, and training configuration. See [testing](docs/testing.md) for details.

Dependency installation time depends on the network and package cache and cannot be estimated reliably. Pip displays download progress; exit code zero indicates success. Interrupt with Ctrl-C if needed, then rerun to reuse cached downloads.

### Configure training

GPU training uses **Linux, Ray, Megatron, and SGLang**. Follow the [training guide](docs/training.md) to prepare the environment, convert checkpoints, and configure an existing Ray cluster. Then configure the services for your task:

| Task | Policy tools and environment | Setup |
| --- | --- | --- |
| Deep Research | Search, page fetching, browser summarization, and answer judging | [Deep Research guide](docs/deep_research.md) |
| SWE | Harbor-managed containers, native tool execution, replay, and test verification | [SWE guide](docs/swe.md) |

Inspect the training configurations:

```bash
python scripts/launch.py deep_research --describe
python scripts/launch.py swe --describe
```

Follow the [training guide](docs/training.md#preview-and-launch) to prepare checkpoints and data, preview the command, and launch training. It also describes how to monitor progress and manage checkpoints.

### Evaluate checkpoints

Serve a checkpoint with SGLang, then run the evaluation for your task:

| Task | Evaluation entry point | Setup |
| --- | --- | --- |
| BrowseComp / GAIA-text | [Deep Research evaluation](adaptive_branching/shells/eval/run_browsecomp_eval.sh) | [Evaluation guide](docs/evaluation.md#deep-research) |
| SWE-bench Verified / Lite | [SWE evaluation](adaptive_branching/tools/swe/run_lightning_verified.py) | [Evaluation guide](docs/evaluation.md#software-engineering) |

Evaluations save per-task results and support resuming interrupted runs. The [evaluation guide](docs/evaluation.md) describes data preparation, model serving, scoring, and progress monitoring.

## Core Implementation

| Component | Entry point |
| --- | --- |
| Full/local rollout collection | [Shared collector](adaptive_branching/src/deep_research/fully_async_value_cliff_collector.py) |
| Consequential error localization | [Locator](adaptive_branching/src/deep_research/value_cliff_locator.py) |
| Repair rubric and local rewards | [Rubric](adaptive_branching/src/deep_research/value_cliff_rubric.py), [reward evaluation](adaptive_branching/src/deep_research/value_cliff_reward.py) |
| Deep Research agent | [Search/browse agent](adaptive_branching/src/deep_research/agent.py) |
| SWE agent and state restoration | [SWE agent](adaptive_branching/src/swe/lightning_local.py), [environment replay](adaptive_branching/src/swe/lightning_replay.py) |
| Group-centered advantages | [Training data conversion](miles/ray/rollout/train_data_conversion.py) |
| Policy optimization | [Policy loss](miles/backends/training_utils/loss.py) |

## Acknowledgements

FocalRL builds on [Miles](https://github.com/radixark/miles) for rollout generation and policy optimization. We thank the Miles team for their open-source training framework, and the authors of OpenSeeker, RedSearcher, WebDancer, DeepDive, WebSailor, and SWE-Smith for making their work and data publicly available.

## Contributing

This project welcomes contributions and suggestions; see [CONTRIBUTING.md](CONTRIBUTING.md) for details.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/). For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Security

Please do not report security vulnerabilities through public GitHub issues. Instead, follow the instructions in [SECURITY.md](SECURITY.md).

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft trademarks or logos is subject to and must follow [Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/legal/intellectualproperty/trademarks/usage/general). Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject to those third-party's policies.

## License

FocalRL is licensed under the [MIT License](LICENSE). Third-party components included in this repository retain their respective licenses; see [NOTICE](NOTICE).

## Citation

```bibtex
@inproceedings{fan2027focalrl,
  title={Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning},
  author={Shengda Fan and Zihao Tang and Shengze Huang and Murong Ma and Haizhen Huang and Weiwei Deng and Yeyun Gong and Jian Jiao and Yankai Lin},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027},
  url={https://arxiv.org/abs/2612.37570}
}
```
