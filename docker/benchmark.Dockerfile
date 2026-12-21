# *** SU vs pyseiskit benchmarks: Seismic Unix and uv. uv installs the mounted repo, with the
# *** benchmarks group, into an environment under /tmp, compiling pyseiskit's C math modules.
FROM docker.io/cadu21/seismic-unix@sha256:8c1c9e9e8ff1f16be539c5cd5e36204fca0b12735d63f6748c165688ef9ce565
# *** Python headers (Python.h) for compiling pyseiskit's C math modules
RUN apt-get update && apt-get install -y --no-install-recommends python3-dev && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/tmp/venv UV_CACHE_DIR=/tmp/uv-cache
WORKDIR /workspace
ENTRYPOINT ["uv", "run", "--locked", "--no-dev", "--group", "benchmarks", "python", "-m", "benchmarks"]
