# Agent container

A Hermes agent (Claude) in a rootless, capability-free container, for developing pyseiskit,
running benchmarks against Seismic Unix and documenting them. Start it with `make agent`.

## What it can change

| Path | Access | Why |
| --- | --- | --- |
| repo root (`pyseiskit/`, `demos/`, `docs/`, `benchmarks/`, new folders) | read-write | the work itself |
| `.git` | read-only | it is the host's checkout; the agent opens PRs from its own clone in its Hermes volume |
| `.github/`, `pyproject.toml`, `uv.lock`, `README.md`, `LICENSE`, `.gitignore` | read-only | CI publishes to PyPI from them |
| `Makefile`, `compose.yml`, `compose.agent-runner.yml`, `docker/`, `.dockerignore`, `.agents/` | read-only | its own container and config |
| `.agents/hermes.yaml` | read-write | mounted as its Hermes config, so `hermes config set` works |
| `benchmarks/data/` | read-only | benchmark datasets (contents gitignored) |

The container venv lives in its own volume (`UV_PROJECT_ENVIRONMENT`), so it never touches
a host `.venv`. Seismic Unix 44R28 is in the image (`CWPROOT=/opt/cwp/44R28`).

## Setup

1. Credentials, in `.secrets/` (gitignored, hidden inside the container):
   - `agent.env` with `GH_APP_ID=<GitHub App id>`;
   - the GitHub App private key (`*.private-key.pem`), mounted read-only at `/run/secrets`.
2. Benchmark datasets: put them in `benchmarks/data/`.
3. `make agent`. On the first start, log in to Claude: `claude` -> `/login`, then
   `hermes chat --provider anthropic`.

The agent's repo skills live in `.agents/skills/` (`github-prs`: pushes and PRs as the
GitHub App).

Jupyter, when started inside the container on port 8888, is reachable at
`http://127.0.0.1:8888` on the host only.

## Agent runner

`make agent-runner` starts the same agent from its own compose file
(`compose.agent-runner.yml`) and image (`docker/agent-runner.Dockerfile`), with two more
permissions:

- the host's cgroups: it runs as the container's root, in the host cgroup namespace, with
  `/sys/fs/cgroup` read-write, so the benchmark measures from inside it as `make benchmark`
  does;
- every NVIDIA GPU of the host, by its CDI name (`nvidia.com/gpu=all`). The host needs the
  NVIDIA driver, the NVIDIA Container Toolkit and its CDI spec (`nvidia-ctk cdi list`; if
  empty, `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`), and docker 28.3+
  or podman 4.1+ (older docker: `"features": {"cdi": true}` in `/etc/docker/daemon.json`);
  without them the runner doesn't start.

Under rootless podman, the container's root is the host user. Under rootful docker it is
the host's root: files it writes in the repo belong to root, and it can write every cgroup
on the host. Its volumes (Claude login, venv, Hermes state) are its own, so log in to
Claude again on its first start. It also publishes port 8888: run it or the agent, not
both.
