# syntax=docker/dockerfile:1
ARG TARGET_CPU=znver5

FROM rust:1-bookworm AS build
ARG TARGET_CPU
WORKDIR /app

# Cache crate dependencies cleanly before copying source.
COPY Cargo.toml Cargo.lock* ./
RUN mkdir -p src/bin \
    && echo "pub fn _stub() {}" > src/lib.rs \
    && echo "fn main() {}" > src/bin/server.rs \
    && echo "fn main() {}" > src/bin/bench.rs \
    && cargo build --release --bin scribe \
    && rm -rf src

COPY src/ ./src/
RUN RUSTFLAGS="-C target-cpu=${TARGET_CPU}" cargo build --release --bin scribe \
    && strip target/release/scribe

FROM debian:bookworm-slim AS runtime
RUN groupadd -g 1000 scribe \
    && useradd -u 1000 -g 1000 -M -d /var/lib/scribe -s /usr/sbin/nologin scribe \
    && mkdir -p /var/lib/scribe/models /tmp \
    && chown -R 1000:1000 /var/lib/scribe /tmp

COPY --from=build /app/target/release/scribe /usr/local/bin/scribe

USER 1000:1000
WORKDIR /var/lib/scribe
ENV SCRIBE_LISTEN=0.0.0.0:8787 \
    SCRIBE_CCD=all \
    SCRIBE_MODEL=/var/lib/scribe/models/parakeet-v3-int8.zen
EXPOSE 8787
ENTRYPOINT ["/usr/local/bin/scribe"]
