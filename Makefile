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

.PHONY: agent benchmark

agent:
	@test -f .secrets/agent.env || { echo "Missing .secrets/agent.env, see docs/agentContainer.md"; exit 1; }
	# Build (cached, so cheap when nothing changed) and start the agent detached
	$(COMPOSE) up -d --build agent
	# Attach to it. Detach without stopping it with "ctrl + P + Q".
	$(CONTAINER_ENGINE) attach pyseiskit-agent

benchmark:
	# Build the image (cached, so cheap when nothing changed), then run once
	$(COMPOSE) build benchmark
	$(COMPOSE) run --rm benchmark
