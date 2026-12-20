# Research Gap Analysis (`CalibQD` Focus)

This document keeps only the six verified open gaps targeted by **CalibQD** across System 1 dual-process models, decision models, evolutionary algorithms, and their intersections.

---

## 1. Open Gaps Targeted by `CalibQD`

- **`G-S1-01` — Risk-Controlled System 1 to System 2 Deferral**
  - **Gap**: Fast-to-slow routers lack finite-sample error bounds when inputs form non-exchangeable task clusters or move out of distribution.
  - **Where prior work stops**: `Confidence-Routed Cascades` `[C11]` cuts mean latency 6.6x on ToxicChat, yet out-of-domain inputs trigger confident fast-model errors that skip escalation. `ConformalEDA` `[C12]` proves sample-level conformal prediction collapses (`0.505` vs `0.90` target coverage) on clustered data unless the calibration unit matches the exchangeable episode or cluster.

- **`G-DM-02` — Detecting Value-Predictive Breakdown in Imperfect World Models**
  - **Gap**: Planning with fast, imperfect world models lacks an online detector that flags when imagined rollouts leave reliable value-predictive support.
  - **Where prior work stops**: `VPFlow` `[C20]` shows latent world models trained on Monte Carlo goal-reaching value beat state-predictive planners (`TD-MPC2` `[C19]`), even with large latent state error, yet lacks an online out-of-support trigger.

- **`G-EA-01` — Uncertainty-Penalized Quality-Diversity Under Tight Budgets**
  - **Gap**: Surrogate-assisted Quality-Diversity (QD) algorithms lack scaled uncertainty penalties over both returns and behavior descriptors, so elitism locks onto hallucinated optima.
  - **Where prior work stops**: `BOP-Elites` `[C40]` uses Gaussian processes, which scale cubically ($O(N^3)$) and break down in policy spaces. Standard libraries (`QDax` `[C36]`, `[C51]`, `pyribs` `[C37]`, `[C53]`, `CMA-MAE` `[C38]`) assume cheap external rollouts.

- **`G-EA-02` — Online Repertoire Selection Under Unmodeled Dynamics Changes**
  - **Gap**: QD methods compress archives into descriptor-conditioned actors, yet lack a fast online selector that picks the right backup niche when physics change.
  - **Where prior work stops**: `DCG-MAP-Elites` `[C43]`, `DCRL-MAP-Elites` `[C44]`, `QDAC` `[C45]`, and `BFM-QD` `[C46]` learn diverse skills, but require manual descriptor conditioning or slow trial-and-error adaptation at test time.

- **`G-INT-03` — World-Model-Guided QD for Sample-Limited Sequential Control**
  - **Gap**: Offline sequential control agents cannot run millions of real rollouts, while existing world-model searches either optimize one policy (`VPFlow` `[C20]`) or skip uncertainty filtering (`QDOS` `[C48]`).

- **`G-INT-04` — Evolutionary Synthesis of Dual-Process Decision Repertoires**
  - **Gap**: No method evolves a diverse repertoire of fast System 1 policies inside a value-predictive world model under scaled uncertainty, distills it into one latent actor (avoiding the `-1.55 pp` drop of explicit multi-teacher routing in `EvoDRL` `[C49]`), and switches niches before escalating to System 2 planning.

---

## 2. Verified Sources (`[C11]`–`[C55]`)

| Citation ID | Title | Authors & Year | Canonical URL / ID | Source Type | Verified Claim |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `[C11]` | Confidence-Routed Cascades From Encoders to Large Language Models for Fast Detection of Unsafe and Jailbreak Prompts | Abdulazeez Mohammed, Narin Bilal, Buse Yaren Kazangirler, Alimata Olabissi, Dini Zinatou, Ammar Mohammed, 2026 | https://arxiv.org/abs/2612.24715 | arXiv preprint | Cuts mean prompt latency 6.6x by deferring low-confidence inputs, yet out-of-domain attacks cause confident encoder errors. |
| `[C12]` | ConformalEDA: Coverage-Guaranteed ML Predictors and Risk-Controlled Decisions in the Physical Design Flow | Jeffery Wu, 2026 | https://arxiv.org/abs/2612.23665 | arXiv preprint | Proves sample-level conformal scaling fails (`0.505` vs `0.90` target) on clustered data and defines multi-draw exchangeable calibration. |
| `[C19]` | TD-MPC2: Scalable, Robust World Models for Continuous Control | Nicklas Hansen, Hao Su, Xiaolong Wang, 2023 | https://arxiv.org/abs/2310.16828 | arXiv preprint | Learns decoder-free latent world models for local trajectory planning across 104 online continuous control tasks. |
| `[C20]` | VPFlow: Value-Predictive Planning with Imperfect World Models for Offline Goal Reaching | Yunzhe Hu, Dong Xu, 2026 | https://arxiv.org/abs/2610.27280 | arXiv preprint | Trains latent world models via Monte Carlo goal-reaching value regression and plans in flow noise space via evolutionary search. |
| `[C36]` | QDax: A Library for Quality-Diversity and Population-based Algorithms with Hardware Acceleration | Felix Chalumeau, Bryan Lim, Raphael Boige, Maxime Allard, Luca Grillotti et al., 2023 | https://arxiv.org/abs/2308.03665 | arXiv preprint | Provides JIT-compiled JAX implementations of MAP-Elites, neuroevolution, and QD-RL across GPUs and TPUs. |
| `[C37]` | pyribs: A Bare-Bones Python Library for Quality Diversity Optimization | Bryon Tjanaka, Matthew C. Fontaine, David H. Lee, Yulun Zhang, Nivedit Reddy Balam et al., 2023 | https://arxiv.org/abs/2303.00191 | arXiv preprint | Provides a modular Python library separating archives, emitters, and schedulers for QD optimization. |
| `[C38]` | Covariance Matrix Adaptation MAP-Annealing | Matthew C. Fontaine, Stefanos Nikolaidis, 2022 | https://arxiv.org/abs/2205.10752 | arXiv preprint | Introduces CMA-MAE with archive threshold annealing to fix premature exploration abandonment in CMA-ME. |
| `[C40]` | BOP-Elites, a Bayesian Optimisation Approach to Quality Diversity Search with Black-Box descriptor functions | Paul Kent, Adam Gaier, Jean-Baptiste Mouret, Juergen Branke, 2023 | https://arxiv.org/abs/2307.09326 | arXiv preprint | Uses Gaussian process surrogates and Bayesian acquisition to run QD search with black-box fitness and descriptor evaluations. |
| `[C43]` | MAP-Elites with Descriptor-Conditioned Gradients and Archive Distillation into a Single Policy | Maxence Faldor, Félix Chalumeau, Manon Flageat, Antoine Cully, 2023 | https://arxiv.org/abs/2303.03832 | arXiv preprint | Introduces DCG-MAP-Elites, using descriptor-conditioned critics for variation and distilling the archive into one versatile policy. |
| `[C44]` | Synergizing Quality-Diversity with Descriptor-Conditioned Reinforcement Learning | Maxence Faldor, Félix Chalumeau, Manon Flageat, Antoine Cully, 2023 | https://arxiv.org/abs/2401.08632 | arXiv preprint | Introduces DCRL-MAP-Elites, injecting descriptor-conditioned RL actor solutions into offspring batches each generation. |
| `[C45]` | Quality-Diversity Actor-Critic: Learning High-Performing and Diverse Behaviors via Value and Successor Features Critics | Luca Grillotti, Maxence Faldor, Borja G. León, Antoine Cully, 2024 | https://arxiv.org/abs/2403.09930 | arXiv preprint | Unifies value and successor-feature critics via constrained actor-critic optimization to learn diverse locomotion skills. |
| `[C46]` | Behavioral Foundation Models for Quality Diversity | Nazim Bendib, Nicolas Perrin-Gilbert, Olivier Sigaud, 2026 | https://arxiv.org/abs/2609.35615 | arXiv preprint | Runs QD search inside the compact latent space of Behavioral Foundation Models, beating parameter-space QD in sparse manipulation. |
| `[C48]` | Learning Hierarchical Skill Policies with Offline Quality-Diversity Reinforcement Learning | Tanachai Anakewat, Takayuki Osa, Tatsuya Harada, 2026 | https://arxiv.org/abs/2608.19684 | arXiv preprint | Introduces QDOS, pretraining advantage-weighted diverse skills from offline RL datasets for hierarchical skill reuse. |
| `[C49]` | EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback | Junyi Bian, Chenghao Yang, Haipang Wu, Qiang Wang, Jitao Sang, 2026 | https://arxiv.org/abs/2612.24603 | arXiv preprint | Evolves a 22-teacher LLM portfolio on sparse feedback, distills into a 0.8B student, and reports `-1.55 pp` from explicit routing. |
| `[C51]` | adaptive-intelligent-robotics/QDax | Adaptive Intelligent Robotics Lab contributors, 2023-2026 | https://github.com/adaptive-intelligent-robotics/QDax | GitHub repository | Official JAX implementation of accelerated Quality-Diversity and QD-RL algorithms (~371 stars). |
| `[C53]` | icaros-usc/pyribs | ICAROS Lab contributors, 2023-2026 | https://github.com/icaros-usc/pyribs | GitHub repository | Official Python Quality-Diversity optimization library supporting MAP-Elites and CMA-MAE (~276 stars). |
| `[C55]` | nicklashansen/tdmpc2 | Nicklas Hansen, Hao Su, Xiaolong Wang, 2023-2026 | https://github.com/nicklashansen/tdmpc2 | GitHub repository | Official PyTorch implementation of TD-MPC2 latent world-model continuous control (~1,022 stars). |
