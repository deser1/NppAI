FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 nodejs g++ rustc && rm -rf /var/lib/apt/lists/*
USER 65534:65534
WORKDIR /tmp
