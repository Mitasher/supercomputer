FROM debian:bookworm-slim AS toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libc6-dev make libopenmpi-dev openmpi-bin python3 \
    python3-numpy python3-matplotlib \
    && rm -rf /var/lib/apt/lists/*

FROM toolchain AS slurm
RUN apt-get update && apt-get install -y --no-install-recommends \
    munge slurmctld slurmd slurm-client slurm-wlm-basic-plugins \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/slurm-docker.conf /etc/slurm/slurm.conf
RUN printf 'CgroupPlugin=cgroup/v1\n' > /etc/slurm/cgroup.conf \
    && install -d -o munge -g munge /run/munge \
    && install -d -o slurm -g slurm /var/spool/slurmctld \
    && install -d /var/spool/slurmd
WORKDIR /work
