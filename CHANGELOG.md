# Changelog

All notable changes to `runcove-openai-agents`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, a minor bump may break).

## [Unreleased]

## [0.1.0] - 2026-12-30

### Added

- **OpenAI Agents SDK sandbox agents can run in Cove VMs.** This adapter gives each run a VM of its own, runs the agent's commands and keeps its files there, and deletes the VM afterwards; every VM also expires by itself. The README has an example that runs without a server. A file or a saved workspace over 100 MiB is refused instead of read into your program's memory; two options change that.
