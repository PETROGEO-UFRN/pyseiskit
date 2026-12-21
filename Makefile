# Prefers podman when installed, falls back to docker.
CONTAINER_ENGINE := $(shell command -v podman >/dev/null 2>&1 && echo podman || echo docker)

ifeq ($(CONTAINER_ENGINE),podman)
# podman-compose (>= 1.1), without its default pod: each service runs on its own.
export PODMAN_COMPOSE_PROVIDER := podman-compose
# podman-compose ignores compose's `cgroup: host`, so the agent and the benchmark ask podman
# for it directly (it applies to `up` too, which creates containers with the run arguments)
COMPOSE_FLAGS := --in-pod false --podman-run-args=--cgroupns=host
endif

COMPOSE = $(CONTAINER_ENGINE) compose $(COMPOSE_FLAGS)

# `make agent NO_COMPOSE=1`: the agent service of compose.yml with plain podman, for hosts
# without compose. Keep it in step with compose.yml. Volume names are the ones compose gives
# them in a checkout named pyseiskit, so both ways share the agent's state.
AGENT_RUN_ARGS := --detach --interactive --tty --name pyseiskit-agent \
	--cgroupns=host --user 0:0 \
	--security-opt no-new-privileges:true --security-opt label=disable --cap-drop ALL \
	--tmpfs /tmp:rw,noexec,nosuid,nodev --tmpfs /workspace/.secrets:notmpcopyup \
	--env-file .secrets/agent.env \
	--publish 127.0.0.1:8888:8888 \
	--volume $(CURDIR):/workspace \
	--volume $(CURDIR)/.git:/workspace/.git:ro \
	--volume $(CURDIR)/.github:/workspace/.github:ro \
	--volume $(CURDIR)/pyproject.toml:/workspace/pyproject.toml:ro \
	--volume $(CURDIR)/uv.lock:/workspace/uv.lock:ro \
	--volume $(CURDIR)/README.md:/workspace/README.md:ro \
	--volume $(CURDIR)/LICENSE:/workspace/LICENSE:ro \
	--volume $(CURDIR)/.gitignore:/workspace/.gitignore:ro \
	--volume $(CURDIR)/Makefile:/workspace/Makefile:ro \
	--volume $(CURDIR)/compose.yml:/workspace/compose.yml:ro \
	--volume $(CURDIR)/.dockerignore:/workspace/.dockerignore:ro \
	--volume $(CURDIR)/docker:/workspace/docker:ro \
	--volume $(CURDIR)/.agents:/workspace/.agents:ro \
	--volume $(CURDIR)/.agents/hermes.yaml:/home/agent/.hermes/config.yaml \
	--volume $(CURDIR)/.secrets:/run/secrets:ro \
	--volume $(CURDIR)/data:/workspace/data:ro \
	--volume /sys/fs/cgroup:/sys/fs/cgroup:rw \
	--volume pyseiskit_agent-claude:/home/agent/.claude \
	--volume pyseiskit_agent-venv:/home/agent/.venvs \
	--volume pyseiskit_agent-hermes-state:/home/agent/.hermes \
	--volume pyseiskit_agent-hermes-sessions:/home/agent/.hermes/sessions \
	--volume pyseiskit_agent-hermes-memories:/home/agent/.hermes/memories \
	--volume pyseiskit_agent-hermes-skills:/home/agent/.hermes/skills \
	--volume pyseiskit_agent-hermes-cron:/home/agent/.hermes/cron \
	--volume pyseiskit_agent-hermes-hooks:/home/agent/.hermes/hooks

.PHONY: agent benchmark

agent:
	@test -f .secrets/agent.env || { echo "Missing .secrets/agent.env, see docs/agentContainer.md"; exit 1; }
ifdef NO_COMPOSE
	# Build (cached, so cheap when nothing changed)
	podman build --tag pyseiskit-agent --file docker/agent.Dockerfile .
	# Like compose up: a new container only when the image changed (the state is in volumes)
	if [ "$$(podman container inspect --format '{{.Image}}' pyseiskit-agent 2>/dev/null)" != "$$(podman image inspect --format '{{.Id}}' pyseiskit-agent)" ]; then \
		podman rm --force --ignore pyseiskit-agent && podman run $(AGENT_RUN_ARGS) pyseiskit-agent; \
	fi
	podman start pyseiskit-agent
	# Attach to it. Detach without stopping it with "ctrl + P + Q".
	podman attach pyseiskit-agent
else
	# Build (cached, so cheap when nothing changed) and start the agent detached
	$(COMPOSE) up -d --build agent
	# Attach to it. Detach without stopping it with "ctrl + P + Q".
	$(CONTAINER_ENGINE) attach pyseiskit-agent
endif

benchmark:
	# Build the image (cached, so cheap when nothing changed), then run once
	$(COMPOSE) build benchmark
	$(COMPOSE) run --rm benchmark
