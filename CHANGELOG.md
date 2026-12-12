# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- Count by example: `POST /api/v1/count-like` and the agent tool `exemplar_count` count every item like the one(s) the user tapped, with no trained weights. Rotation- and scale-tolerant OpenCV 5 template matching, oriented item outlines, same-SKU colour check and a self-tuning threshold that flags ambiguous results. See `docs/competition/EXEMPLAR_COUNTING.md`.

## [0.1.0] - 2026-02-22
### Added
- MVP full stack: Next.js frontend, FastAPI backend, Postgres, MinIO, Nginx.
- CVAT labeling workflow and dataset tooling.
- YOLO training/evaluation/export pipeline and model registry docs.
- Production-lite operations package: CI/CD workflows, staging deployment, backups, runbook, and release playbook.
