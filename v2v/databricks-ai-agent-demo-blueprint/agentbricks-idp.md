# Intelligent Document Processing (IDP) with AI Functions: Reference

This file covers Databricks SQL AI functions for production IDP: document parsing, classification, information extraction, enrichment and RAG preparation. Build and tune them in the Agent Bricks IDP agents or in SQL. For scheduled production runs, use **AI Function tasks in Lakeflow Jobs**.

> **Three ways to run IDP. All are current.**
> 1. **Agent Bricks IDP agents.** [Document Parsing](https://docs.databricks.com/aws/en/agents/agent-bricks/document-parsing), [Information Extraction](https://docs.databricks.com/aws/en/agents/agent-bricks/info-extraction) and [Classification](https://docs.databricks.com/aws/en/agents/agent-bricks/classification) in the Agent Bricks UI. Use them for no-code setup, schema and label drafting, visual validation, and evaluation against a labeled UC table.
> 2. **SQL AI functions** (`ai_parse_document`, `ai_extract`, `ai_classify`) for development, custom joins, and pipelines.
> 3. **AI Function tasks in Lakeflow Jobs (Beta)** for scheduled, incremental production runs (section below).
>
> Only two older flows are legacy: the [old version of Information Extraction](https://docs.databricks.com/aws/en/agents/agent-bricks/key-info-extraction) (use the current Information Extraction) and [Custom LLM](https://docs.databricks.com/aws/en/agents/agent-bricks/custom-llm) (use `ai_query`). See [Legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/).
>
> 📖 [IDP overview](https://docs.databricks.com/aws/en/agents/agent-bricks/intelligent-document-processing) · [AI Functions overview](https://docs.databricks.com/aws/en/large-language-models/ai-functions/) · [ai_parse_document](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document) · [ai_classify](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify) · [ai_extract](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_extract) · [ai_enrich](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich) · [AI Function tasks for jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/)

---

## Capability Matrix

| Capability | Agent Bricks UI | SQL Function | Lakeflow Jobs task (Beta) | Use Case |
|---|---|---|---|---|
| Document Parsing | Document Parsing | `ai_parse_document` | AI Function task → Document Parsing | PDFs, DOCX, images, PPTs → structured text + tables |
| Information Extraction | Information Extraction | `ai_extract` | AI Function task → Information Extraction | Pull structured fields from text/docs via schema |
| Classification | Classification | `ai_classify` | AI Function task → Classification | Assign categories to text/docs (2–500 labels in SQL; 2–10 on the job task, 1–10 with `multilabel`) |
| Enrichment | — | `ai_enrich` (Beta) | — (SQL/notebook task) | Augment rows with AI-generated fields, optionally grounded in search |
| RAG Preparation | — | `ai_prep_search` (Beta) | — (SQL/notebook task) | Chunk parsed docs for AI Search indexing |

The same functions are also available through REST APIs and an Asynchronous API (Beta). See the [IDP overview](https://docs.databricks.com/aws/en/agents/agent-bricks/intelligent-document-processing).

---

## Production Default: AI Function Tasks in Lakeflow Jobs (Beta)

📖 [AI Function tasks for jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) · [Document Parsing task](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/document-parsing) · [Information Extraction task](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/information-extraction) · [Classification task](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/classification) · [DABs `ai_function_task` keys](https://docs.databricks.com/aws/en/dev-tools/bundles/job-task-types)

An AI Function task is a native job task type. In the Jobs UI, the **Document intelligence** category has three IDP task types: **Document Parsing** (`ai_parse_document`), **Information Extraction** (`ai_extract`) and **Classification** (`ai_classify`). You don't write any SQL or notebook code. Use them for any IDP use case that needs to run on a schedule or on file arrival. From the docs: "Each run processes only the files or rows that were added, changed, or deleted since the previous run. In the Jobs API and Declarative Automation Bundles, an AI Function task is an `ai_function_task`, and its function setting determines its type: `ai_parse_document`, `ai_extract`, or `ai_classify`."

**Use this for any scheduled or incremental document pipeline:** new invoices, claims or contracts landing in a volume. Keep the SQL patterns in this file for dev exploration, for `ai_enrich` / `ai_prep_search`, and for a custom gold-layer join.

Key facts (verify against the docs before building, because the feature is in Beta):
- **Enable:** a workspace admin turns on **Lakeflow AI Function Task** on the Previews page. DABs needs Databricks CLI **1.24.0+**: per the [DABs task types page](https://docs.databricks.com/aws/en/dev-tools/bundles/job-task-types), the bundle schema in 1.23.0 lacks `ai_function_task`. **Older CLIs (e.g. Homebrew 1.17) still exit 0 on `bundle validate`, printing only `Warning: unknown field: ai_function_task`.** Treat any validate warning as a failure.
- **Input (one per task):**
  - `volume.volume_path`: every file in a UC volume or folder. Use this for parsing. File events are recommended on the volume. **It's recursive: it includes all subfolders.** Point it at the input folder only, and write `image_output_path` (or any other output) outside that path. Otherwise the next run ingests your own output files.
  - `delta_table`: every row of a table, with `table_name`, `input_column` and optional `merge_key_columns`. The table needs **change data feed** enabled, and row tracking if you don't set `merge_key_columns`.
- **Output:** a streaming table that the task creates and manages (`output.catalog`, `output.schema`, optional `output.table`), with columns `id`, `response` (VARIANT) and `error`. The schema must already exist. Later tasks read `{{tasks.<task_key>.output.table_name}}`. **`response` holds the function's whole result**, so query one level deeper than in SQL: `response:response.invoice_id.value` (extract), `response:response[0].value` (classify). Join classify and extract outputs on `id` for a type-filtered gold table (verified end to end).
- **Settings changes** (labels, fields, instructions) apply only to inputs processed after the change. To reprocess everything, set a new output table name.
- **Limits:** one active run per task, and about 20 or fewer concurrent runs recommended. Classification tasks take **2–10 labels** (1–10 with `multilabel`), compared with 2–500 in SQL.

**DABs: parse → extract chain.** This is the docs' own example from the [DABs AI Function task](https://docs.databricks.com/aws/en/dev-tools/bundles/job-task-types) page. The extraction task reads the parsing task's output table, its `response` column, and uses `id` to identify rows (`merge_key_columns: [id]`). The docs say: "To classify the parsed documents instead, replace the `ai_extract` function with an `ai_classify` function."

```yaml
resources:
  jobs:
    parse_and_extract_invoices:
      name: parse_and_extract_invoices
      tasks:
        - task_key: parsing
          ai_function_task:
            volume:
              volume_path: /Volumes/main/finance/invoices
            output:
              catalog: main
              schema: finance
            ai_parse_document:
              version: '2.0'

        - task_key: extraction
          depends_on:
            - task_key: parsing
          ai_function_task:
            delta_table:
              table_name: '{{tasks.parsing.output.table_name}}'
              input_column: response
              merge_key_columns: [id]
            output:
              catalog: main
              schema: finance
              table: invoice_fields
            ai_extract:
              version: '2.1'
              schema: |
                {
                  "invoice_id": {"type": "string", "description": "Unique invoice identifier"},
                  "total_amount": {"type": "number", "description": "Total invoice amount"}
                }
```

**Classification task fed from the parse output** (tested end to end on 2026-11-13 with CLI 1.26.0). The structure follows the docs' Classification example. The docs say: "To classify the parsed documents instead, replace the `ai_extract` function with an `ai_classify` function."

```yaml
        - task_key: classification
          depends_on:
            - task_key: parsing
          ai_function_task:
            delta_table:
              table_name: '{{tasks.parsing.output.table_name}}'
              input_column: response
              merge_key_columns: [id]
            output:
              catalog: main
              schema: finance
            ai_classify:
              version: '2.1'
              inline_labels:
                labels:
                  - name: invoice
                    description: A bill with an invoice number, line items, a total and a due date.
                  - name: receipt
                    description: Proof of a completed payment.
                  - name: other
                    description: Anything that is not an invoice or a receipt.
              instructions: Classify finance documents received by the accounts payable team.
              enable_rationales: true
```

For a table that isn't parse output (for example support tickets), set `table_name` to the three-part name, `input_column` to the text column (for example `body`), and `merge_key_columns` to its primary key.

To run on new files automatically, add a job trigger (for example, file arrival on the volume). This needs Databricks CLI **1.24.0+** to deploy. Run `databricks bundle validate` first and confirm it prints **no** warnings.

**Output `id`** for a volume input is the full file URI (`dbfs:/Volumes/...`). With one shared extraction schema, non-matching document types (receipts, letters) can still come back with *populated* fields (in testing a receipt returned an `invoice_number` and a letter an invoice ID), so always filter on the classification output. Filter by the classification output, or use one extract task per type.

Other `ai_extract` task options: `instructions`, and `mode: MODE_PRECISION` for complex fields and long documents. Other `ai_classify` options: `multilabel`, `enable_confidence_scores` and `enable_rationales`. `ai_parse_document` also takes `image_output_path`. That's snake_case in the job task and DABs; in SQL the option is `imageOutputPath`, and `image_output_path` fails there.

**Type-specific gold tables:** an AI Function task applies one schema to every row. When there is one schema per document type, add a downstream SQL or pipeline task that joins the classify and extract outputs on `id`, or add one extract task per type over a filtered input table. Always include a catch-all label (`other`), as the [Classification task](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/classification) page recommends.

**Alternative: Lakeflow Spark Declarative Pipelines.** If the IDP flow is part of a larger medallion pipeline, use Auto Loader → `ai_parse_document` → `ai_classify` in a pipeline ([tutorial](https://docs.databricks.com/aws/en/ldp/tutorial-file-pipelines), Beta, needs the FILE type preview). Bronze is a streaming table; silver and gold are materialized views.

**Cost:** AI function inference is billed under the `AI_FUNCTIONS` product, separately from compute. Filter `system.billing.usage` on `product_features.ai_functions.ai_function` (for example `'AI_PARSE_DOCUMENT'`). See the [AI Functions overview](https://docs.databricks.com/aws/en/large-language-models/ai-functions/).

---

## Architecture: IDP Medallion Pipeline

Every IDP pipeline follows the bronze → silver → gold medallion pattern with AI functions at each layer:

```
┌─────────────────────────────────────────────────────────────────────────┐
│  BRONZE                SILVER                             GOLD         │
│                                                                        │
│  raw_documents ──▶ parsed_documents ──▶ classified_docs ──▶ extracted  │
│  (READ_FILES /     (ai_parse_document)  (ai_classify)      (ai_extract)│
│   Auto Loader)                                                         │
│                                          Optional:                     │
│                                          ai_enrich (grounded augment)  │
│                                          ai_prep_search (RAG chunks)   │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Design Principles

1. **Materialize after every AI function call** — AI functions are expensive. Write intermediate results to Delta tables so re-runs skip completed steps.
2. **Filter errors between stages** — Check for parsing errors before classifying; check classification errors before extracting.
3. **Type-specific gold tables** — Each document category gets its own extraction schema and gold table.
4. **Version pinning** — Always specify `version` in the options map for reproducibility.
5. **Composability** — `ai_classify` and `ai_extract` accept VARIANT output from `ai_parse_document` directly. No string casting needed.

---

## 1. Document Parsing (`ai_parse_document`)

Converts PDFs, DOCX, images (PNG/JPG/TIFF), and PPTs into structured VARIANT output with layout information (headers, paragraphs, tables, footers).

### Version Recommendation

Always use version `2.0`:
```sql
ai_parse_document(content, MAP('version', '2.0'))
```

Version 2.0 returns tables as HTML, which preserves structure better for downstream extraction.

### Bronze Layer: Ingest Raw Documents

**Batch from UC Volume:**
```python
from pyspark.sql import functions as F

SOURCE_PATH = "/Volumes/<catalog>/<schema>/<volume>/"

raw_docs_df = (
    spark.read.format("binaryFile")
    .load(SOURCE_PATH)
    .select(
        F.col("path"),
        F.col("content"),
        F.col("modificationTime").alias("file_modified_at"),
        F.col("length").alias("file_size_bytes"),
    )
)
raw_docs_df.write.mode("overwrite").saveAsTable(f"{FQ}.raw_documents")
```

**Streaming with Auto Loader:**
```python
raw_stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "binaryFile")
    .option("cloudFiles.schemaLocation", f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/_schema")
    .load(SOURCE_PATH)
)

raw_stream.writeStream \
    .option("checkpointLocation", f"/Volumes/{CATALOG}/{SCHEMA}/<volume>/_checkpoint") \
    .trigger(availableNow=True) \
    .toTable(f"{FQ}.raw_documents")
```

### Silver Layer: Parse Documents

```python
parsed_df = (
    spark.table(f"{FQ}.raw_documents")  # Read from table for UC lineage
    .select(
        F.col("path"),
        F.expr("ai_parse_document(content, MAP('version', '2.0'))").alias("parsed_content"),
    )
)

# CRITICAL: Materialize to avoid re-invoking ai_parse_document on re-runs
parsed_df.write.mode("overwrite").saveAsTable(f"{FQ}.parsed_documents")
parsed_df = spark.table(f"{FQ}.parsed_documents")
```

### Supported Formats

| Format | Extension | Notes |
|---|---|---|
| PDF | .pdf | Best support; handles complex layouts, tables, charts |
| Word | .doc, .docx | Full text + table extraction |
| PowerPoint | .ppt, .pptx | Slide-by-slide extraction |
| Images | .png, .jpg, .tiff | OCR-based extraction |

### Output Structure (VARIANT)

The parsed output contains structured elements under `document.elements`:
```json
{
  "document": {
    "pages": [{"id": 0}, {"id": 1}],
    "elements": [
      {"id": 0, "type": "title", "content": "Contract Agreement", "confidence": 0.98},
      {"id": 1, "type": "text", "content": "This agreement...", "confidence": 0.95},
      {"id": 2, "type": "table", "content": "<table>...</table>", "confidence": 0.92}
    ]
  },
  "error_status": null,
  "metadata": {"version": "2.0"}
}
```

### Error Handling

Always filter parsing errors before downstream processing:
```python
parsed_clean = (
    spark.table(f"{FQ}.parsed_documents")
    .filter("is_variant_null(parsed_content:error_status)")
)
```

### Gotchas

- `ai_parse_document` is compute-intensive — **never** call it redundantly. Always materialize results.
- The Document Parsing UI lets you visually validate output before scaling to full datasets. In SQL, check a 5–10 document `LIMIT` sample (inspect `document.elements`) before you scale up or schedule the job task.
- For RAG downstream, pipe parsed output through `ai_prep_search` (Beta) for semantic chunking.
- Serverless compute does not support `.cache()` — use temp tables instead.

---

## 2. Classification (`ai_classify`)

Assigns predefined categories to text or VARIANT content. Supports 2–500 labels in v2.

### Version Recommendation

Use version `2.1` for new work (recommended). V2.1 supports confidence scores and rationales on top of V2.0 features:
- Labels with descriptions (JSON object, not just array)
- Up to 500 labels (v1 limited to 20)
- `instructions` option for task context
- `multilabel` option for multi-label classification
- Direct VARIANT input from `ai_parse_document` (no string casting)

### Simple Classification (Array Labels)

```sql
SELECT ai_classify(
    'Customer cannot complete checkout due to payment error.',
    '["billing_error", "product_defect", "account_issue", "feature_request"]',
    MAP('version', '2.1')
);
-- Returns: {"response": [{"value": "billing_error"}], "metadata": {"version": "2.1"}, "error_message": null}
```

### Labels with Descriptions (Recommended for Accuracy)

Provide label descriptions to improve classification quality:
```sql
SELECT ai_classify(
    content_column,
    '{
        "billing_error": "Payment, invoice, or refund issues",
        "product_defect": "Any malfunction, bug, or breakage",
        "account_issue": "Login failures, password resets",
        "feature_request": "Customer suggestions for improvements"
    }',
    MAP('version', '2.1')
) AS classification
FROM support_tickets;
```

### Classification with Instructions

Add domain-specific instructions to improve accuracy:
```sql
SELECT ai_classify(
    parsed_content,  -- VARIANT from ai_parse_document
    '{"service_agreement": "Ongoing services with SLAs and fees", "nda": "Confidentiality or non-disclosure terms", "other": "Anything else"}',
    MAP('version', '2.1', 'instructions', 'Classify SEC-filed legal agreements. Focus on the primary purpose of the contract, not ancillary clauses.')
) AS classification
FROM parsed_documents;
```

### Multi-Label Classification

```sql
SELECT ai_classify(
    description,
    '["urgent", "billing", "technical", "feedback"]',
    MAP('version', '2.1', 'multilabel', 'true')
) AS tags
FROM tickets;
```

### IDP Pipeline Pattern: Classify After Parsing

```python
CLASSIFICATION_LABELS = json.dumps({
    "consulting_agreement": "Professional services, advisory, or consulting engagements",
    "marketing_agreement": "Advertising, promotion, or co-marketing arrangements",
    "hosting_agreement": "Cloud hosting, SaaS, or infrastructure service contracts",
    "affiliate_agreement": "Revenue sharing, referral, or affiliate partnerships",
})

CLASSIFICATION_INSTRUCTIONS = (
    "Classify each legal agreement by its primary purpose. "
    "Focus on the contract's core obligations, not ancillary clauses."
)
# Escape single quotes for SQL embedding
CLASSIFICATION_INSTRUCTIONS_SQL = CLASSIFICATION_INSTRUCTIONS.replace("'", "''")

classified_df = (
    spark.table(f"{FQ}.parsed_documents")
    .filter("is_variant_null(parsed_content:error_status)")
    .select(
        F.col("path"),
        F.col("parsed_content"),
        F.expr(f"""
            ai_classify(
                parsed_content,
                '{CLASSIFICATION_LABELS}',
                MAP('version', '2.1', 'instructions', '{CLASSIFICATION_INSTRUCTIONS_SQL}')
            )
        """).alias("classification"),
    )
    .select(
        F.col("path"),
        F.col("parsed_content"),
        F.col("classification"),
        F.expr("classification:response[0].value::STRING").alias("document_type"),
    )
)

# Materialize to avoid re-invoking ai_classify
classified_df.write.mode("overwrite").saveAsTable(f"{FQ}.classified_documents")
classified_df = spark.table(f"{FQ}.classified_documents")
```

### 500+ Labels Strategy

For taxonomies > 500 labels:
1. Embed your documents and labels using an embedding model
2. Retrieve top-k candidate labels per document via similarity search
3. Run `ai_classify` on the smaller candidate set

See the official tutorial: "Classify documents with 500+ labels"

### Gotchas

- V2 supports up to 500 labels; v1 supports 20
- The classifier gives strong weight to filename keywords — watch for misleading filenames
- `ai_classify` accepts VARIANT directly from `ai_parse_document` — do NOT cast to string
- V2 max context: 1M tokens; V1 max context: 128K tokens
- Cannot be used with Views

---

## 3. Information Extraction (`ai_extract`)

Extracts structured fields from text or VARIANT content using a schema you define.

### Version Recommendation

Use version `2.1` (recommended) for citation support, or `2.0` for standard extraction:
```sql
ai_extract(content, schema, options => map('version', '2.1'))
```

- **v2.0**: Returns `{"response": {field: value, ...}, "metadata": {...}, "error_message": null}`
- **v2.1**: Returns `{"response": {field: {"value": val, "citation_ids": [...]}, ...}}` with citation support

### Schema Formats

**Simple — Field Names Only (v2.0):**
```sql
SELECT ai_extract(
    'Invoice #12345 from Acme Corp for $1,250.00 dated 2024-01-15',
    '["invoice_id", "vendor_name", "total_amount", "invoice_date"]',
    MAP('version', '2.0')   -- without this it runs as 2.1 and returns {field: {"value": ...}}
);
```

**Advanced — Types and Descriptions (Recommended):**
```sql
SELECT ai_extract(
    'Invoice #12345 from Acme Corp for $1,250.00 dated 2024-01-15',
    '{
        "invoice_id": {"type": "string", "description": "Unique invoice identifier"},
        "vendor_name": {"type": "string", "description": "Legal business name"},
        "total_amount": {"type": "number", "description": "Total invoice amount in USD"},
        "invoice_date": {"type": "string", "description": "Date in YYYY-MM-DD format"}
    }',
    options => map('version', '2.1')
);
```

**Nested Objects and Arrays:**
```sql
SELECT ai_extract(
    document_text,
    '{
        "header": {
            "type": "object",
            "properties": {
                "contract_id": {"type": "string"},
                "effective_date": {"type": "string", "description": "YYYY-MM-DD"}
            }
        },
        "parties": {
            "type": "array",
            "description": "All parties to the agreement",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "description": "e.g. Client, Vendor, Consultant"}
                }
            }
        },
        "total_value": {"type": "number", "description": "Total contract value in USD"}
    }',
    options => map('version', '2.1')
) AS extracted
FROM parsed_documents;
```

### Supported Types

| Type | Description |
|---|---|
| `string` | Text values |
| `number` | Floating point numbers |
| `integer` | Whole numbers |
| `boolean` | true/false |
| `enum` | One of a predefined set of values |
| `object` | Nested structured object |
| `array` | List of items (with `items` sub-schema) |

### IDP Gold Layer: Type-Specific Extraction

Each document type gets a tailored extraction schema:

```python
EXTRACTION_SCHEMAS = {
    "consulting_agreement": json.dumps({
        "scope_of_work": {"type": "string", "description": "Brief summary of services"},
        "compensation": {"type": "string", "description": "Payment terms and amounts"},
        "effective_date": {"type": "string", "description": "YYYY-MM-DD"},
        "term_length": {"type": "string", "description": "Duration of the agreement"},
    }),
    "marketing_agreement": json.dumps({
        "territory": {"type": "string", "description": "Geographic or market scope"},
        "campaign_type": {"type": "string", "description": "Type of marketing campaign"},
        "budget": {"type": "number", "description": "Total campaign budget in USD"},
        "performance_metrics": {"type": "string", "description": "KPIs or success criteria"},
    }),
    "hosting_agreement": json.dumps({
        "sla_uptime": {"type": "string", "description": "Uptime guarantee percentage"},
        "monthly_fee": {"type": "number", "description": "Monthly hosting fee in USD"},
        "data_location": {"type": "string", "description": "Data center region or country"},
        "support_tier": {"type": "string", "description": "Support level (e.g. 24/7, business hours)"},
    }),
}

# Extract per document type into separate gold tables
classified = spark.table(f"{FQ}.classified_documents")
gold_dfs = {}

for doc_type, schema in EXTRACTION_SCHEMAS.items():
    schema_sql = schema.replace("'", "''")
    gold_df = (
        classified
        .filter(F.col("document_type") == doc_type)
        .select(
            F.col("path"),
            F.col("document_type"),
            F.expr(f"""
                ai_extract(
                    parsed_content,
                    '{schema_sql}',
                    MAP('version', '2.1')
                )
            """).alias("extracted"),
        )
    )
    gold_dfs[doc_type] = gold_df
    gold_df.write.mode("overwrite").saveAsTable(f"{FQ}.gold_{doc_type}s")
    print(f"Wrote {gold_df.count()} rows to {FQ}.gold_{doc_type}s")
```

### Composability with ai_parse_document

The canonical composability pattern — parse then extract:
```sql
WITH parsed AS (
    SELECT
        path,
        ai_parse_document(content, MAP('version', '2.0')) AS parsed_content
    FROM read_files('/Volumes/<catalog>/<schema>/<volume>/', format => 'binaryFile')
)
SELECT
    path,
    ai_extract(
        parsed_content,
        '{"invoice_id": {"type": "string"}, "vendor": {"type": "string"}, "total": {"type": "number"}}',
        MAP('version', '2.1')
    ) AS extracted
FROM parsed;
```

### REST API Usage

```bash
curl -X POST "$DATABRICKS_HOST/api/2.0/ai-functions/ai-extract" \
  -H "Authorization: Bearer $DATABRICKS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Invoice #12345 from Acme Corp for $1,250.00 dated 2024-01-15",
    "schema": {
        "vendor_name": {"type": "string"},
        "total_amount": {"type": "number"}
    }
  }'
```

Rate limit: 120 requests/min/workspace by default.

### Gotchas

- 128K token max context length
- Union schema types are NOT supported
- Fields may be null if not found in the content — always handle nulls downstream
- Type validation is enforced for integer, number, boolean, and enum types
- v2.1 wraps each leaf in `{"value": ..., "citation_ids": [...]}` — unwrap with `:response.field.value`
- Schema descriptions significantly improve extraction accuracy — always use the advanced schema format

---

## 4. Enrichment (`ai_enrich`)

Augments rows with AI-generated fields, optionally grounded in AI Search indexes or web search.

### Requirements

- DBR 18.2+ or serverless environment version 3+
- For grounded enrichment: AI Search indexes

### Basic Enrichment (No Grounding)

```sql
SELECT ai_enrich(
    company_name,
    '["industry", "headquarters_country", "year_founded"]'
) AS enriched
FROM companies;
```

### Grounded in AI Search Index

```sql
SELECT
    ticket_id,
    ai_enrich(
        customer_description,
        '{
            "affected_product": {"type": "string"},
            "suggested_resolution": {"type": "string"},
            "documentation_url": {"type": "string"}
        }',
        knowledge_sources => PARSE_JSON('[{
            "type": "vector_search",
            "description": "Product documentation and troubleshooting guides",
            "config": {
                "index_name": "support.docs.product_documentation",
                "text_col": "content",
                "doc_uri_col": "doc_url"
            }
        }]')
    ) AS enriched
FROM support_tickets;
```

`"type": "vector_search"` is the current knowledge-source type for an **AI Search index** (AI Search is the new name for Vector Search). Per the [ai_enrich docs](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich), it's "One of `vector_search` (an AI Search index), `web_search`, or `mcp`", so don't rename it.

### Grounded in Web Search

```sql
SELECT ai_enrich(
    company_name,
    '{
        "hq_address": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "country": {"type": "string"}
            }
        },
        "founding_year": {"type": "integer"}
    }',
    knowledge_sources => PARSE_JSON('[{"type": "web_search", "config": {}}]'),
    options => MAP('instructions', 'Ground each field in current public sources. Use null when unverifiable.')
) AS enriched
FROM companies;
```

### Best Practices

- **Grounding dramatically improves accuracy** — always ground in an AI Search index when domain-specific knowledge exists
- Use `instructions` option to guide enrichment behavior
- Nested schemas (objects, arrays) are supported
- Data stays within the Databricks security perimeter

---

## 5. RAG Preparation (`ai_prep_search` — Beta)

Transforms parsed documents into semantic chunks ready for AI Search indexing:

```sql
SELECT ai_prep_search(parsed_content) AS chunks
FROM parsed_documents;
```

Use after `ai_parse_document` to create chunked output suitable for embedding and indexing in AI Search. This replaces manual chunking strategies for many use cases.

---

## Building Agents with AI Functions as Tools

AI functions can be exposed as UC Function tools for agents via `UCFunctionToolkit`. This lets agents dynamically parse, classify, and extract from documents within a conversational flow.

### UC Function Wrappers for AI Functions

```sql
-- Document parsing tool
CREATE OR REPLACE FUNCTION <catalog>.<schema>.parse_document(
    doc_path STRING
) RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Parses a document from the knowledge base volume and returns structured content.'
RETURN (
    SELECT to_json(ai_parse_document(
        content, MAP('version', '2.0')
    ))
    FROM read_files(doc_path, format => 'binaryFile')
    LIMIT 1
);

-- Classification tool
CREATE OR REPLACE FUNCTION <catalog>.<schema>.classify_text(
    content STRING
) RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Classifies text into one of the predefined support categories.'
RETURN (
    SELECT to_json(ai_classify(
        content,
        '{"billing": "Payment and invoice issues",
         "technical": "Product bugs or errors",
         "account": "Login and access problems",
         "feature_request": "Enhancement suggestions"}',
        MAP('version', '2.1')
    ))
);

-- Extraction tool
CREATE OR REPLACE FUNCTION <catalog>.<schema>.extract_invoice(
    invoice_text STRING
) RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Extracts structured invoice fields from raw text.'
RETURN (
    SELECT to_json(ai_extract(
        invoice_text,
        '{
            "invoice_id": {"type": "string", "description": "Invoice number"},
            "vendor": {"type": "string", "description": "Vendor name"},
            "total": {"type": "number", "description": "Total amount in USD"},
            "due_date": {"type": "string", "description": "Payment due date YYYY-MM-DD"}
        }',
        MAP('version', '2.1')
    ))
);
```

### Agent Integration

Add these functions to your agent's `UC_FUNCTIONS` list:
```python
UC_FUNCTIONS = [
    f"{FQ}.parse_document",
    f"{FQ}.classify_text",
    f"{FQ}.extract_invoice",
    f"{FQ}.get_customer_info",  # other tools
]
```

The agent can then orchestrate multi-step IDP workflows conversationally:
1. User uploads or references a document
2. Agent calls `parse_document` to extract structure
3. Agent calls `classify_text` to determine document type
4. Agent calls the appropriate extraction tool based on classification
5. Agent summarizes findings with source citations

---

## Dev Notebook Structure (then promote to a Job)

Use this layout to explore and tune in development. For production, move parse, classify and extract into [AI Function tasks](#production-default-ai-function-tasks-in-lakeflow-jobs-beta). Keep the notebook only for the steps a job task can't do: type-specific gold joins, `ai_enrich` and `ai_prep_search`.

| Cell | Purpose |
|------|----------|
| 1 | Title + architecture diagram (markdown) |
| 2 | `%pip install` + config constants (CATALOG, SCHEMA, SOURCE_PATH) |
| 3 | Bronze: Ingest raw documents from UC Volume |
| 4 | Silver: Parse with `ai_parse_document` + materialize |
| 5 | Silver: Classify with `ai_classify` + materialize |
| 6 | Gold: Extract type-specific fields with `ai_extract` |
| 7 | (Optional) Enrich with `ai_enrich` for grounded augmentation |
| 8 | (Optional) RAG prep with `ai_prep_search` |
| 9 | Quality validation: sample outputs + error rates |
| 10 | Persist to permanent Delta tables |
| 11 | Monitoring: extraction accuracy benchmarks |

---

## Quality Improvement: Instructions, Examples & Evaluation for IDP

Getting instructions, labels, and schemas right is the highest-leverage quality improvement for IDP pipelines. This section covers how to tune each AI function and validate results.

### Writing Effective Instructions for ai_classify

The `instructions` option (≤20,000 chars) provides global context that applies to all classification decisions.

**Template for strong classification instructions:**
```
[Task framing]: "Classify [document type] by [classification dimension]."
[Input description]: "Inputs are [description of content, source, format]."
[Tie-breaking rules]: "When a document fits multiple categories, [rule]."
[Known pitfalls]: "[Warning about common misclassifications]."
```

**Example — Legal document classification:**
```python
CLASSIFICATION_INSTRUCTIONS = (
    "Classify SEC-filed legal agreements by their primary contractual purpose. "
    "Inputs are parsed legal documents that may contain multiple clauses and obligations. "
    "When a document contains multiple agreement types (e.g., a hosting agreement with "
    "consulting addendum), classify by the primary obligation stated in Section 1 or the "
    "recitals. Filenames may be misleading — always classify based on document content, "
    "not the filename or path."
)
```

**Example — Support ticket classification:**
```python
CLASSIFICATION_INSTRUCTIONS = (
    "Classify customer support tickets by the primary issue the customer needs resolved. "
    "Inputs are email threads that may mention multiple problems. Pick the issue that "
    "triggered the ticket, not ancillary complaints. If the customer explicitly states "
    "their main concern, use that. Distinguish billing errors (charge disputes, payment "
    "failures) from account issues (login problems, profile changes)."
)
```

### Designing Labels with Descriptions for ai_classify

Always use the JSON object format with descriptions for production workloads:

```python
# Good: descriptions disambiguate close labels
LABELS = json.dumps({
    "consulting_agreement": "Professional services, advisory, or consulting engagements "
                            "where one party provides expertise or labor to another",
    "marketing_agreement": "Advertising, promotion, co-marketing, or brand partnership "
                           "arrangements focused on customer acquisition or awareness",
    "hosting_agreement":   "Cloud hosting, SaaS, infrastructure, or platform service "
                           "contracts for technology resource provisioning",
    "affiliate_agreement": "Revenue sharing, referral fee, or affiliate partnership "
                           "contracts where compensation is tied to referred business",
})

# Bad: no descriptions, labels are ambiguous
LABELS_BAD = json.dumps(["consulting", "marketing", "hosting", "affiliate"])
```

**Label design rules:**
- 2–500 labels (v2.1). For >500 labels, use the embedding retrieval + ai_classify pattern
- Label names: 1–100 chars. Descriptions: 0–1,000 chars
- Each description should define the category boundary, not just restate the label name
- Differentiate close labels explicitly in descriptions
- Use domain vocabulary from actual documents

### Writing Effective Schemas for ai_extract

Schema descriptions are the single most impactful quality lever for extraction accuracy.

**Template for strong field descriptions:**
```
[What to extract]: "The [field meaning]."
[Where to find it]: "Typically found in [document location]."
[Format specification]: "In [format] format."
[Edge case handling]: "If [condition], return [value]."
```

**Example — Invoice extraction schema with rich descriptions:**
```python
INVOICE_SCHEMA = json.dumps({
    "invoice_id": {
        "type": "string",
        "description": "The unique invoice identifier, typically prefixed with INV- or #. "
                       "Found in the document header or top-right corner."
    },
    "vendor_name": {
        "type": "string",
        "description": "The legal business name of the vendor issuing the invoice. "
                       "Use the full legal name, not abbreviations or trade names."
    },
    "total_amount": {
        "type": "number",
        "description": "The final total amount due after all taxes, discounts, and "
                       "adjustments. In USD. If multiple currencies appear, use the "
                       "USD equivalent stated on the invoice."
    },
    "invoice_date": {
        "type": "string",
        "description": "The date the invoice was issued, in YYYY-MM-DD format. "
                       "If only month/year is given, use the first of the month."
    },
    "payment_terms": {
        "type": "enum",
        "labels": ["net_30", "net_60", "net_90", "due_on_receipt", "other"],
        "description": "The payment terms specified on the invoice."
    },
    "line_items": {
        "type": "array",
        "description": "All line items listed on the invoice.",
        "items": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Product or service name"},
                "quantity": {"type": "integer", "description": "Number of units"},
                "unit_price": {"type": "number", "description": "Price per unit in USD"},
                "line_total": {"type": "number", "description": "Quantity × unit price"}
            }
        }
    }
})
```

**Schema design rules:**
- Always use advanced schema with types + descriptions (not simple field arrays)
- Types must be lowercase: `string`, `integer`, `number`, `boolean`, `enum`, `array`, `object`
- No SQL DDL types (`STRING`, `DECIMAL`, `DATE`), no JSON Schema keywords (`required`, `anyOf`)
- Use `enum` with `labels` for constrained values — do NOT use `string` + description
- Specify date/time formats in descriptions since there's no `date` type
- Max 256 properties, max depth 12, no nested arrays

### Using Instructions with ai_extract

The `instructions` option (≤20,000 chars) provides document-level context:

```python
EXTRACTION_INSTRUCTIONS = (
    "These are vendor invoices from the accounts payable system. "
    "Extract the final total, not subtotals or estimates. "
    "If a field is not present in the document, return null — do not infer values. "
    "For dates, always convert to YYYY-MM-DD format regardless of the source format. "
    "The invoice number is typically in the header area, prefixed with INV- or #."
)

# Use in the extraction call
extracted_df = (
    parsed_df.select(
        F.col("path"),
        F.expr(f"""
            ai_extract(
                parsed_content,
                '{schema_sql}',
                MAP('version', '2.1',
                    'instructions', '{instructions_sql}',
                    'enableCitations', 'true',
                    'enableConfidenceScores', 'true')
            )
        """).alias("extracted"),
    )
)
```

### Confidence-Based Routing to Human Review

Use confidence scores to route uncertain results to human review:

```sql
-- Extract with confidence scores
WITH extracted AS (
    SELECT
        path,
        ai_extract(
            parsed_content,
            :extraction_schema,
            MAP('version', '2.1', 'enableConfidenceScores', 'true')
        ) AS result
    FROM parsed_documents
)
SELECT
    path,
    result:response.invoice_id.value::STRING AS invoice_id,
    result:response.invoice_id.confidence_score::DOUBLE AS invoice_id_confidence,
    result:response.total_amount.value::DOUBLE AS total_amount,
    result:response.total_amount.confidence_score::DOUBLE AS amount_confidence,
    CASE
        WHEN result:response.total_amount.confidence_score::DOUBLE < 0.8
          OR result:response.invoice_id.confidence_score::DOUBLE < 0.8
        THEN 'needs_review'
        ELSE 'auto_approved'
    END AS review_status
FROM extracted;
```

### IDP Quality Validation Checklist

Before declaring an IDP pipeline production-ready:

1. **Parse validation**: Sample 5–10 documents per format. Check that tables (returned as HTML), headers and body text are correctly extracted. Use the Document Parsing UI to visually validate, or inspect `document.elements` and `bbox` in SQL.
2. **Classification accuracy**: Run on a labeled test set. Measure per-label precision/recall. Look for systematic misclassifications between close labels.
3. **Extraction accuracy**: Compare extracted fields against ground truth for 10–20 documents per type. Check: correct values, correct types, correct null handling.
4. **Error rates**: Check `is_variant_null(parsed_content:error_status)` filter catches parsing failures. Check classification `error_message` is null via `is_variant_null(classification:error_message)`.
5. **Confidence calibration**: If using confidence-based routing, verify that low-confidence results actually correspond to harder cases.
6. **End-to-end**: Run the full pipeline on a representative sample. Verify gold tables contain expected rows with expected values.

---

## Performance & Cost Best Practices

1. **Batch processing**: Process documents in bulk with Spark DataFrames, not one-at-a-time API calls
2. **Materialize aggressively**: Write to Delta tables after every AI function step
3. **Filter early**: Remove parsing errors before classification; remove classification errors before extraction
4. **Schema precision**: Provide detailed descriptions in extraction schemas — vague schemas produce vague results
5. **Incremental processing**: in production, use [AI Function tasks](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/). They process only new, changed or deleted files and rows. Otherwise use Auto Loader + merge
6. **Rate awareness**: REST API has 120 req/min default; SQL via Spark parallelizes automatically but be aware of compute costs
7. **Temp tables for dev**: Use temp tables with random suffixes during development to avoid collisions
8. **Version pin**: Always specify version in options map for reproducibility across runs