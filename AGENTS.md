# VectorReVamp — Agent Guide

## Purpose

Enterprise intelligent test generation platform. Python 3.8+, parallel-optimized. Generates synthetic training data and test cases.

## Architecture

```mermaid
flowchart TD
    A[Input specs] --> B[Generation engine]
    B --> C{Parallel workers}
    C --> D[Worker 1]
    C --> E[Worker N]
    D --> F[Test cases]
    E --> F
    F --> G[Dataset output]
    G --> H[benchmark_utd.py]
```

## Build

```bash
# Install dependencies
pip install -r requirements.txt
# Run generation
python3 benchmark_utd.py
# Or dispatch Devin generators
./dispatch_devin_generators.sh
```

## Verify

```bash
# Verify
python3 -c 'import vectorrevamp; print("OK")'
# Check generated data
ls dataset/ data/
```

## Key Files

| File | Purpose |
|------|---------|
| (see directory listing) | |

## Notes

- Auto-generated AGENTS.md — update with project-specific details as needed
- Machine: t420 (Debian/Proxmox, 192.168.1.91)
- User: john
