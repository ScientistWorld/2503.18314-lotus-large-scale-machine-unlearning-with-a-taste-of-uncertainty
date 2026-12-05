#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.17 GB
# Estimated disk usage after extraction: 0.18 GB
#
# This script downloads into workspace-local paths so a future user with just
# this repository can run it on a fresh machine. Everything else the gym needs
# (the fixed splits in data/splits/, the shared original model in
# data/original/, and the evaluators' answers) is committed to git; the
# evaluators verify the CIFAR-10 files against the official SHA-256 hashes.

set -euo pipefail

cd /home/user

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10 ]; then
  tmp_dir="data/downloads/tmp_cifar10"
  mkdir -p "$tmp_dir"
  wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -P "$tmp_dir"
  tar -xzf "$tmp_dir/cifar-10-python.tar.gz" -C "$tmp_dir"
  mv "$tmp_dir/cifar-10-batches-py" data/downloads/cifar-10
  rm -rf "$tmp_dir"
fi
