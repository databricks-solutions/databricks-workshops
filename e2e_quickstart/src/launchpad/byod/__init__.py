"""Bring Your Own Data: map your tables onto the Quickstart data contract and run the same pipeline on them.

Flow: mapping YAML (in the `state` volume) → `validate()` → `export` notebook writes contract-format files into the
landing volume → the unchanged Lakeflow pipeline, dashboards, Genie space and app run on your data.
"""
