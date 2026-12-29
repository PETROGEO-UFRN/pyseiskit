# *** The agent-runner image: the agent image, run as the container's root so it can manage
# *** cgroups for benchmark measurements (see compose.agent-runner.yml).
# *** Seismic Unix 44R28 on Ubuntu 24.04 (python3 3.12), for the SU benchmarks.
# *** Pinned by digest: the tag is third-party and `latest` can change underneath.
FROM docker.io/cadu21/seismic-unix@sha256:8c1c9e9e8ff1f16be539c5cd5e36204fca0b12735d63f6748c165688ef9ce565

# The Hermes installer brings its own pinned Python/Node; libatomic1 is required by
# that Node and would otherwise make the installer ask for sudo.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    bash \
    git \
    ca-certificates \
    tar \
    xz-utils \
    libatomic1 \
    && rm -rf /var/lib/apt/lists/*

ENV HOME=/home/agent
ENV PATH=/home/agent/.local/bin:$PATH
# Keep Claude Code's whole state (credentials + .claude.json) in one persisted dir.
# It is also the default credentials path, which Hermes reads to borrow the login.
ENV CLAUDE_CONFIG_DIR=/home/agent/.claude
# The repo's .venv belongs to the host interpreter; the container keeps its own.
ENV UV_PROJECT_ENVIRONMENT=/home/agent/.venvs/pyseiskit

# The runner is the container's root (compose.agent-runner.yml); the installers run as that
# same user (they install under $HOME).
RUN mkdir -p /home/agent/.claude /home/agent/.venvs

WORKDIR /workspace

# ~/.hermes mixes runtime (hermes-agent, installs, tools: ~2.4 GB, baked into the image)
# with user data, which compose persists.
RUN curl -fsSL --compressed https://hermes-agent.nousresearch.com/install.sh | \
    bash -s -- --non-interactive --skip-browser --skip-computer-use

# ~/.hermes is the agent-hermes-state volume, so Hermes' state.db is a real file inside its
# home (Hermes refuses a symlinked one). The installed tree moves to ~/.hermes-runtime and
# the entrypoint links the runtime dirs back into the volume. The empty ~/.hermes is the
# mount point.
RUN mv /home/agent/.hermes /home/agent/.hermes-runtime && mkdir /home/agent/.hermes

# Claude Code: its account login (/login) persists in the agent-claude volume and Hermes
# borrows it.
RUN curl -fsSL --compressed https://claude.ai/install.sh | bash

# pyseiskit is a uv project (uv.lock).
RUN curl -LsSf https://github.com/astral-sh/uv/releases/download/0.13.6/uv-installer.sh | sh

RUN git config --global --add safe.directory /workspace

COPY docker/agent-entrypoint.sh /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
