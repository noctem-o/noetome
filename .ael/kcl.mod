[package]
name = "noetome"
edition = "v0.13.3"
version = "0.1.0"

[dependencies]
ael = { path = ".gen/ael" }
packs = { path = ".gen/packs" }

[ael]
# Exclude generated build outputs (e.g. build/observed.c), downloaded weights,
# raw evidence dumps, published result artifacts, empty package markers, and
# optional AEL evaluation/CI/receipt tooling outside Noetome's computational core.
ignore = [
    "build/**",
    "data/**",
    "evidence/**",
    "results/**",
    "tools/ael/**",
    "noetome/__init__.py",
    "reference/__init__.py",
]
