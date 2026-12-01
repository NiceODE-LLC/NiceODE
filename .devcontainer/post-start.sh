#!/bin/bash
set -e # Exit immediately if a command exits with a non-zero status.

echo "--- Configuring git safe.directory ---"
git config --global --get-all safe.directory | grep -qx /workspaces/PK-Analysis || \
  git config --global --add safe.directory /workspaces/PK-Analysis

echo "--- Installing Python dependencies ---"
cd /workspaces/PK-Analysis
poetry install

echo "--- Installing R dependencies ---"
# Load renv explicitly so non-interactive sessions target the project library
# prompt = FALSE is required so the background script doesn't hang waiting for a [y/N] user input
R -e 'renv::load(); renv::restore(exclude = "spatial", prompt = FALSE)'

echo "--- Post-start setup complete ---"
