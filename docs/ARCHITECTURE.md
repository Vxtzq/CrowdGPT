
<img src="https://raw.githubusercontent.com/Vxtzq/CrowdGPT/refs/heads/main/docs/diagram.jpeg" alt="The CrowdGPT architecture"/>

# System architecture

CrowdGPT has two parts. A coordinator (the server) hands out work and merges the results into the model, and many clients run on volunteers' machines and do the training. Any client that speaks the coordinator's API can take part, with or without a GUI.

A task is a slice of the dataset, a seed and a number of training steps. The client asks the coordinator for one, downloads the current weights of the model the task names from Hugging Face (today [CrowdGPT/Crowd-v1.7](https://huggingface.co/CrowdGPT/Crowd-v1.7)), trains for that many steps and uploads its weight delta. It trains with PyTorch or with one of the native engines (crowdgpt-rs, Burn and CrowdGPT v2), depending on the machine and the backend chosen.

Most tasks are given to two clients of similar speed, which the coordinator pairs into a pool. Both train the same slice with the same seed and step count, and the coordinator compares their deltas before it applies them. Some logged-in accounts with a good record also get solo tasks, and the coordinator still checks every solo delta before using it. Accepted deltas are merged into the global model and the new weights are published for the next tasks.

The client never runs code from the coordinator. It receives weights, data and task settings. New code only arrives as a client release signed with the maintainer's key, see [SECURITY.md](../SECURITY.md).

The site goes into more detail in [Architecture](https://crowdgpt.net/docs/architecture/), [From a task to a change in the model](https://crowdgpt.net/docs/tasks/), [How results are merged](https://crowdgpt.net/docs/merging/), [Engines and kernels](https://crowdgpt.net/docs/engines-and-kernels/) and [Is it safe to run?](https://crowdgpt.net/docs/is-it-safe/).

In this repository, [project-architecture.md](project-architecture.md) follows each step to the code that does it, and [repo-architecture.md](repo-architecture.md) says where the code, tests, scripts and container files are.

## Website

The public site is `docs/`, which GitHub Pages publishes from `main`. Its pages are edited here directly, along with `version.txt`, `version.txt.sig`, `announcement.txt` and `motd.txt`.
