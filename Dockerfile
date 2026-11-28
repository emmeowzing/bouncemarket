# syntax=docker/dockerfile:1@sha256:572cebbc2b15e6f84c077742952674889cb63cd5e9b80abdffcbe587b6f19183
# Python matches .python-version; the index digest includes native amd64 and arm64 images.
FROM python:3.14.10-slim-trixie@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    XDG_CACHE_HOME=/tmp/cache

# Tini owns PID 1; OpenMP is required by the locked CPU scientific wheels.
RUN echo 'INFO Installing container runtime prerequisites' >&2 \
    && apt-get update \
    && apt-get install --yes --no-install-recommends tini=0.19.0-3+b8 libgomp1=14.2.0-19 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 bouncemarket \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash bouncemarket \
    && mkdir /work /workspace \
    && chown bouncemarket:bouncemarket /work /workspace

FROM base AS tooling

# Poetry stays outside the application environment and never enters the production image.
RUN echo 'INFO Installing pinned build tooling' >&2 \
    && python -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir poetry==2.5.2 \
    && python -m venv /workspace/.venv
ENV VIRTUAL_ENV=/workspace/.venv \
    PATH=/workspace/.venv/bin:/opt/poetry/bin:$PATH \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false
WORKDIR /workspace
COPY pyproject.toml poetry.lock poetry.toml ./

FROM tooling AS dependencies
ARG TARGETARCH
RUN --mount=type=cache,id=bouncemarket-poetry-${TARGETARCH},target=/root/.cache/pypoetry,sharing=locked \
    echo 'INFO Installing locked runtime dependencies' >&2 \
    && poetry sync --only main --no-root

FROM dependencies AS development-dependencies
RUN --mount=type=cache,id=bouncemarket-poetry-${TARGETARCH},target=/root/.cache/pypoetry,sharing=locked \
    echo 'INFO Installing locked development dependencies' >&2 \
    && poetry sync --no-root

FROM node:26.13.1-trixie-slim@sha256:abe7e5a82b61a8ef67b315b85497c9e65173387ccf2f4a029248184b8e020be5 AS node

FROM base AS development
RUN echo 'INFO Installing development system tools' >&2 \
    && apt-get update \
    && apt-get install --yes --no-install-recommends git=1:2.47.3-0+deb13u1 gnupg=2.4.7-21+deb13u1 \
        libatomic1=14.2.0-19 libstdc++6=14.2.0-19 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=tooling /opt/poetry /opt/poetry
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=node /usr/local/LICENSE /usr/local/share/licenses/node/LICENSE
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
# Keep the large dependency layer independent of source edits; set ownership during its single copy.
COPY --from=development-dependencies --chown=bouncemarket:bouncemarket /workspace/.venv /workspace/.venv
ENV VIRTUAL_ENV=/workspace/.venv \
    PATH=/workspace/.venv/bin:/opt/poetry/bin:$PATH \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_CREATE=false
WORKDIR /workspace
USER 10001:10001
COPY --chown=bouncemarket:bouncemarket scripts/documentation/package.json scripts/documentation/package-lock.json scripts/documentation/
RUN echo 'INFO Installing locked JavaScript development checks' >&2 \
    && npm --prefix scripts/documentation ci --ignore-scripts
COPY --chown=bouncemarket:bouncemarket . .
RUN echo 'INFO Installing the editable development CLI' >&2 \
    && poetry install --only-root
ARG SOURCE_REVISION=unknown
LABEL org.opencontainers.image.source="https://github.com/emmeowzing/bouncemarket" \
    org.opencontainers.image.revision="$SOURCE_REVISION" \
    org.opencontainers.image.licenses="Apache-2.0"
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "bouncemarket"]
CMD ["--help"]

FROM dependencies AS package
COPY README.md LICENSE ./
COPY pkg ./pkg
ARG PACKAGE_VERSION
RUN echo 'INFO Building and installing the production wheel' >&2 \
    && if [ -n "$PACKAGE_VERSION" ]; then poetry version "$PACKAGE_VERSION"; fi \
    && poetry build --format wheel

FROM base AS production
ENV VIRTUAL_ENV=/workspace/.venv \
    PATH=/workspace/.venv/bin:$PATH
ARG SOURCE_REVISION=unknown
LABEL org.opencontainers.image.title="Bounce Market Prediction" \
    org.opencontainers.image.description="CPU trajectory modeling and the Bounce Market CLI" \
    org.opencontainers.image.source="https://github.com/emmeowzing/bouncemarket" \
    org.opencontainers.image.licenses="Apache-2.0" \
    org.opencontainers.image.revision="$SOURCE_REVISION"
COPY --from=dependencies /workspace/.venv /workspace/.venv
RUN --mount=type=bind,from=package,source=/workspace/dist,target=/tmp/wheels \
    echo 'INFO Installing the accepted application wheel over the cached runtime' >&2 \
    && python -m pip install --no-deps --no-cache-dir /tmp/wheels/*.whl
WORKDIR /work
USER 10001:10001
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "bouncemarket"]
CMD ["--help"]
