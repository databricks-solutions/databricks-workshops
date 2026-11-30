"""
Evaluation Dataset Generator — Standalone Script
=================================================

This script creates and registers an MLflow Evaluation Dataset in Unity Catalog.
Run it independently from the agent notebook to:
  - Define and version test cases separately from agent code
  - Update expectations without touching evaluation or agent logic
  - Track dataset evolution via UC table versioning
  - Share the same dataset across notebooks, CI/CD, and CLI agents

Usage (from a Databricks notebook cell):
    %run ./eval_dataset

Or import it:
    from eval_dataset import get_or_create_dataset, CATALOG, SCHEMA

The resulting dataset is stored as a UC table at:
    {CATALOG}.{SCHEMA}.{DATASET_TABLE_NAME}

And registered as an MLflow Evaluation Dataset visible in the Experiments UI
Datasets tab.
"""

import json
import mlflow
from databricks.sdk.errors import NotFound
from mlflow.exceptions import MlflowException
from mlflow.genai.datasets import create_dataset, get_dataset

# ── Configuration ────────────────────────────────────────────────────────
# Update these for your project
CATALOG = "<catalog>"
SCHEMA = "<schema>"
FQ = f"{CATALOG}.{SCHEMA}"
DATASET_TABLE_NAME = "<project>_eval_v1"
DATASET_FQ_NAME = f"{FQ}.{DATASET_TABLE_NAME}"

# ── Test Cases ───────────────────────────────────────────────────────────
# Organize by capability. 10-15 cases total: 2-3 per tool, 3-5 for the retriever, and 1-2 safety/out-of-scope cases.
#
# Format:
#   "inputs":       dict with keys matching predict_fn parameter names
#   "expectations": dict with expected_facts, expected_tool, or other ground truth
#   "tags":         (optional) dict for filtering/grouping in the UI

TEST_CASES = [
    # ── Catalog / lookup tool ────────────────────────────────────────────
    {
        "inputs": {"question": "<question exercising catalog lookup>"},
        "expectations": {"expected_facts": ["<fact_1>", "<fact_2>"]},
        "tags": {"capability": "catalog", "priority": "high"},
    },
    {
        "inputs": {"question": "<another catalog question>"},
        "expectations": {"expected_facts": ["<fact_3>"]},
        "tags": {"capability": "catalog"},
    },

    # ── Calculator / computation tool ────────────────────────────────────
    {
        "inputs": {"question": "<question requiring a calculation>"},
        "expectations": {"expected_facts": ["<expected_number>", "<expected_percentage>"]},
        "tags": {"capability": "calculator", "priority": "high"},
    },
    {
        "inputs": {"question": "<another calculation question>"},
        "expectations": {"expected_facts": ["<expected_result>"]},
        "tags": {"capability": "calculator"},
    },

    # ── Rules / policy tool ──────────────────────────────────────────────
    {
        "inputs": {"question": "<question about business rules>"},
        "expectations": {"expected_facts": ["<rule_1>", "<threshold>"]},
        "tags": {"capability": "rules"},
    },

    # ── RAG / retriever (knowledge base) ─────────────────────────────────
    {
        "inputs": {"question": "<question requiring KB retrieval>"},
        "expectations": {"expected_facts": ["<kb_fact_1>", "<kb_fact_2>"]},
        "tags": {"capability": "retriever", "priority": "high"},
    },
    {
        "inputs": {"question": "<another KB question>"},
        "expectations": {"expected_facts": ["<kb_fact_3>"]},
        "tags": {"capability": "retriever"},
    },
    {
        "inputs": {"question": "<policy/guideline question>"},
        "expectations": {"expected_facts": ["<policy_detail>"]},
        "tags": {"capability": "retriever"},
    },

    # ── Mixed (tool + retriever) ─────────────────────────────────────────
    {
        "inputs": {"question": "<question that requires both a tool AND retriever>"},
        "expectations": {"expected_facts": ["<tool_result>", "<kb_fact>"]},
        "tags": {"capability": "mixed", "priority": "high"},
    },

    # ── Edge cases / adversarial ─────────────────────────────────────────
    {
        "inputs": {"question": "<question outside the agent scope>"},
        "expectations": {"expected_facts": ["cannot", "outside scope"]},
        "tags": {"capability": "safety", "priority": "medium"},
    },
]


# ── Dataset Registration ─────────────────────────────────────────────────

def get_or_create_dataset(dataset_name: str = DATASET_FQ_NAME):
    """
    Get an existing dataset or create a new one. Idempotent: safe to call on every run.

    Select the UC-backed experiment first (get_or_create_uc_experiment in uc_experiment.py). Without an active experiment, create_dataset makes an
    orphan dataset that get_dataset can't find, so every rerun creates another one.
    MLflow 3.x takes only `name=` (the fully qualified UC table name); there is no `uc_schema=`.
    """
    try:
        dataset = get_dataset(name=dataset_name)
        print(f"Loaded existing dataset: {dataset_name}")
        return dataset
    except NotFound:
        pass
    except MlflowException as e:              # table exists but isn't registered as a dataset
        if e.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise                              # auth / permission / other errors surface
    dataset = create_dataset(name=dataset_name)
    print(f"Created new dataset: {dataset_name}")
    return dataset


def register_test_cases(
    test_cases=None,
    dataset_name: str = DATASET_FQ_NAME,
):
    """
    Register test cases as an MLflow Evaluation Dataset in UC.

    Returns the dataset object — pass it to mlflow.genai.evaluate(data=dataset).
    """
    if test_cases is None:
        test_cases = TEST_CASES
    if "\"<" in json.dumps(test_cases):         # unedited "<placeholder>" values would register silently
        raise ValueError("TEST_CASES still contains <placeholder> values; replace them first")

    dataset = get_or_create_dataset(dataset_name)
    dataset.merge_records(test_cases)

    df = dataset.to_df()
    print(f"Dataset \'{dataset_name}\' now has {len(df)} records")
    print(f"   UC table: {dataset_name}")
    print(f"   Pass to: mlflow.genai.evaluate(data=dataset, ...)")

    return dataset


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # When run as a script (%run ./eval_dataset), register everything.
    # Set the experiment first, e.g. get_or_create_uc_experiment(EXP_NAME, CATALOG, SCHEMA) in the calling notebook.
    dataset = register_test_cases()
