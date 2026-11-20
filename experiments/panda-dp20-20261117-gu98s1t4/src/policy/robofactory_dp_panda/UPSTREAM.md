# Upstream and adaptations

Source: https://github.com/MARS-EAI/RoboFactory

Frozen ref: 37426a4c67cd307dbff8009c95080975105e0b51.

Nine upstream Python modules were fetched through the GitHub connector because direct GitHub TLS failed from both server and local shell. The upstream model subtree is unmodified; root LICENSE accompanies it.

This is a derived baseline, not an exact reproduction of RoboFactory's independent per-arm evaluation. It uses a joint public-request policy with learned categorical operation, member, support and duration outputs, two separately normalized continuous target slots, causal event windows, masked refusals, and the existing Panda executor.

First experiment: four full-resolution ResNet18 encoders, conditional U-Net widths 64/128/256, horizon 8, history 3, one request executed per observation. DDPM train/inference timesteps 100. Development-only overfit; no generalization claim.

Further explicit adaptations: learned pose/gripper reuse flags preserve exact public-executor hold semantics; predicted operation probabilities condition diffusion identically in training and inference; optional public simulation time distinguishes initial waiting observations. Both epsilon and clean-sample DDPM prediction targets are available and recorded in checkpoint configuration. These choices must be reported when comparing this derived baseline with RoboFactory results.

The event-driven interface learns target requests, contact declarations and durations. The unchanged production controller executes the requested motion. This is not a learned low-level torque controller, and an accepted request is not equivalent to overall task success.
