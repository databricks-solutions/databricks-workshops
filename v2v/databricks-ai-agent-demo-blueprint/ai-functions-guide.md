# Databricks AI Functions: Complete Guide & Best Practices

Databricks provides a comprehensive set of SQL AI functions that bring LLM capabilities directly into your data pipelines. These functions run natively in SQL (and Spark DataFrames via `F.expr()`), require no infrastructure setup, and can be composed together for sophisticated workflows.

---

## AI Functions Map: When to Use What

| Use Case | Function | What It Does | Input | Output |
|---|---|---|---|---|
| **Document Parsing** | `ai_parse_document` | PDF/DOCX/images/PPT → structured content | `BINARY` document bytes | `VARIANT` with elements, pages, metadata |
| **Classification** | `ai_classify` | Assign 2–500 labels to text/docs | `STRING` or `VARIANT` | `VARIANT` with response labels |
| **Information Extraction** | `ai_extract` | Pull structured fields via schema | `STRING` or `VARIANT` | `VARIANT` with typed field values |
| **Data Enrichment** | `ai_enrich` | Augment rows with external knowledge | `STRING` or `VARIANT` | `VARIANT` with values + rationales |
| **Data Redaction / PII Masking** | `ai_mask` | Mask PII entities (names, emails, SSNs) | `STRING` | `STRING` with `[MASKED]` replacements |
| **Text Generation** | `ai_gen` | Generate text from prompts | `STRING` prompt | `STRING` response |
| **Model Queries** | `ai_query` | Query any model endpoint (FM, custom ML, agents) | `STRING` or `STRUCT` | `STRING` or custom `returnType` |
| **Summarization** | `ai_summarize` | Condense long text | `STRING` + optional `max_words` | `STRING` summary |
| **Sentiment Analysis** | `ai_analyze_sentiment` | Detect positive/negative/neutral/mixed | `STRING` | `STRING` sentiment label |
| **Semantic Similarity** | `ai_similarity` | Score text similarity (0–1) | Two `STRING` expressions | `FLOAT` similarity score |
| **Grammar Correction** | `ai_fix_grammar` | Fix grammatical errors | `STRING` | `STRING` corrected text |
| **Translation** | `ai_translate` | Translate between languages | `STRING` + language code | `STRING` translated text |
| **Time Series Forecasting** | `ai_forecast` | Forecast future values from historical data | Table of time series | Table with forecast + confidence intervals |
| **RAG Preparation** | `ai_prep_search` | Chunk parsed docs for AI Search | `VARIANT` from `ai_parse_document` | Semantic chunks for indexing |

---

## Detailed Function Reference & Best Practices

### 1. Document Parsing: `ai_parse_document`

📖 [ai_parse_document reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_parse_document)

**Purpose:** Convert unstructured documents (PDF, DOCX, images, PPT) into structured `VARIANT` output with layout information.

**When to use:**
- You have PDFs, scanned images, Word docs, or PowerPoint files that need processing
- You want to feed document content into `ai_classify`, `ai_extract`, or `ai_enrich`
- You need OCR on scanned documents

**Best practices:**
- Always pin version: `MAP('version', '2.0')` — v2 returns tables as HTML, preserving structure
- Always use `format => 'binaryFile'` with `READ_FILES` — do NOT pass file paths as strings
- **Materialize results to Delta tables** after parsing — `ai_parse_document` is expensive; never call it redundantly
- Filter errors before downstream: `WHERE is_variant_null(parsed:error_status)` (not SQL `IS NULL`)
- Pass `VARIANT` output directly to `ai_classify`/`ai_extract` — do NOT flatten to string (loses structural signal)
- Only flatten to string when passing to `ai_query` for free-form Q&A or summarization
- Use `pageRange` option for large PDFs when you only need specific pages
- Use `imageOutputPath` for visual debugging of parsed output (camelCase in SQL; the Jobs task/DABs key is `image_output_path`). Write it outside any folder a volume-input job task reads, because job volume inputs are recursive

```sql
-- Standard parsing pattern
SELECT
  path,
  ai_parse_document(content, MAP('version', '2.0')) AS parsed
FROM READ_FILES('/Volumes/catalog/schema/volume/', format => 'binaryFile');
```

**Supported formats:** PDF, JPG, JPEG, PNG, TIFF, TIF, DOC, DOCX, PPT, PPTX

---

### 2. Classification: `ai_classify`

📖 [ai_classify reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_classify)

**Purpose:** Assign predefined categories to text or document content.

**When to use:**
- Document routing (invoices vs contracts vs receipts)
- Support ticket categorization
- Content moderation
- Any multi-class labeling task with known categories

**Best practices:**
- Always pin version: `MAP('version', '2.1')`
- Use JSON object labels with descriptions (not simple arrays) for production accuracy
- Add `instructions` option with task framing, tie-breaking rules, and known pitfalls
- Enable `enableConfidenceScores` for routing uncertain results to human review
- Enable `enableRationales` for debugging classification decisions
- Accepts `VARIANT` directly from `ai_parse_document` — do NOT cast to string
- 2–500 labels in v2.1; for larger taxonomies, use embedding retrieval + ai_classify pattern
- Use `multilabel` only when content genuinely belongs to multiple categories

```sql
SELECT ai_classify(
  parsed_content,  -- VARIANT from ai_parse_document
  '{
    "invoice": "Billing documents with line items, totals, and payment terms",
    "contract": "Legal agreements with terms, obligations, and signatures",
    "receipt": "Proof of payment or purchase confirmation"
  }',
  MAP('version', '2.1',
      'instructions', 'Classify business documents by primary type. Focus on content, not filenames.',
      'enableConfidenceScores', 'true')
);
```

---

### 3. Information Extraction: `ai_extract`

📖 [ai_extract reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_extract)

**Purpose:** Pull structured fields from text or documents using a schema you define.

**When to use:**
- Extract invoice fields (ID, vendor, amount, dates)
- Parse contract terms (parties, dates, obligations)
- Structure any free-text into typed fields
- Build gold-layer tables from silver parsed documents

**Best practices:**
- Always pin version: `MAP('version', '2.1')` — adds citations and confidence scores
- Always use advanced schemas with types + descriptions (not simple field arrays)
- Use the ai_extract **user-schema format**, not SQL DDL. It accepts only these keywords: `type`, `description`, `properties`, `items`, `labels`. Others such as `required` fail with "Unsupported keyword"
- Allowed types: `string`, `integer`, `number`, `boolean`, `enum`, `array`, `object` (lowercase only)
- No `required` arrays — all fields are implicitly required-and-nullable
- Add `instructions` describing the document domain and extraction rules
- Enable `enableCitations` for auditability
- Enable `enableConfidenceScores` for routing to human review
- One extraction schema per document type — do NOT fold multiple types into a superset schema
- Specify formats in descriptions (e.g., `"Date in YYYY-MM-DD format"`)

```sql
SELECT ai_extract(
  parsed_content,
  '{
    "invoice_id": {"type": "string", "description": "Unique invoice number, typically in header"},
    "vendor_name": {"type": "string", "description": "Legal business name of the issuing vendor"},
    "total_amount": {"type": "number", "description": "Final total in USD after tax and discounts"},
    "due_date": {"type": "string", "description": "Payment due date in YYYY-MM-DD format"}
  }',
  MAP('version', '2.1',
      'instructions', 'These are vendor invoices. Extract the final total, not subtotals.',
      'enableCitations', 'true',
      'enableConfidenceScores', 'true')
);
```

---

### 4. Data Enrichment: `ai_enrich`

📖 [ai_enrich reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_enrich)

**Purpose:** Augment rows with new columns grounded in external knowledge (web search or AI Search indexes).

**When to use:**
- Enrich entity tables (companies, products, people) with attributes they don't contain
- Add industry, headquarters, stock ticker to a company name
- Ground enrichment in internal knowledge bases via AI Search (formerly Vector Search)
- Chain with `ai_extract` for extract-then-enrich pipelines

**Best practices:**
- Use `knowledge_sources` for grounded enrichment (web or an AI Search index; the source type is still `"vector_search"`) — dramatically improves accuracy
- Pass as named argument: `knowledge_sources => PARSE_JSON('[{"type": "web_search", "config": {}}]')`
- Read values with `:field:value` (each field is an object with `value` + `rationale`)
- Use `instructions` option to guide enrichment behavior
- Use `ai_enrich` for adding NEW data from external sources; use `ai_extract` for pulling data OUT OF existing text
- Beta function — verify current syntax with `docSearch` before use

```sql
SELECT ai_enrich(
  company_name,
  '["industry", "headquarters_city", "year_founded"]',
  knowledge_sources => PARSE_JSON('[{"type": "web_search", "config": {}}]'),
  options => MAP('instructions', 'Ground each field in public sources. Use null when unverifiable.')
):industry:value AS industry
FROM companies;
```

---

### 5. Data Redaction / PII Masking: `ai_mask`

📖 [ai_mask reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_mask)

**Purpose:** Mask sensitive entities in text for privacy and compliance.

**When to use:**
- Anonymize PII in datasets before sharing or analysis
- Create privacy-compliant training datasets
- Redact sensitive information in customer communications
- Comply with GDPR, HIPAA, or other data protection regulations

**Best practices:**
- Specify ALL entity types you want masked (only listed types are masked), e.g. `person`, `email`, `phone`, `ssn`, `address`, `credit_card`
- Apply early in pipelines — mask before storing in downstream tables
- Test on sample data to verify entity detection accuracy
- Combine with `ai_extract` to first extract, then mask specific fields

```sql
-- Mask PII in customer messages
SELECT
  message_id,
  ai_mask(message_text, array('person', 'email', 'phone', 'ssn', 'address')) AS sanitized
FROM customer_messages;

-- Create a privacy-safe analysis table
CREATE TABLE analytics.safe_feedback AS
SELECT
  ticket_id,
  ai_mask(description, array('person', 'email', 'phone')) AS safe_description,
  ai_analyze_sentiment(description) AS sentiment,
  ai_classify(description, '["billing", "technical", "account"]', MAP('version', '2.1')) AS category
FROM support_tickets;
```

---

### 6. Model Queries: `ai_query`

📖 [ai_query reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_query)

**Purpose:** General-purpose function to query any foundation model, custom ML model, or AI agent endpoint.

**When to use:**
- Batch inference on large datasets against any model endpoint
- Query custom ML models (spam detection, anomaly scoring, etc.)
- Run structured output extraction via `responseFormat`
- Multimodal analysis (text + images) with vision models
- Any use case not covered by the specialized AI functions

**Best practices:**
- Use `modelParameters` to control `temperature`, `max_tokens`, etc.
- Use `responseFormat` for structured output (returns typed STRUCT)
- Set `failOnError => false` for batch jobs to avoid single-row failures stopping the pipeline
- For Foundation Model API endpoints, pass the serving endpoint name, e.g. `databricks-claude-sonnet-4-5`
- Use specialized functions (`ai_classify`, `ai_extract`, etc.) when they fit — they're optimized for their tasks
- For multimodal: pass images via `files` parameter from `READ_FILES`

```sql
-- Query a foundation model
SELECT ai_query(
  'databricks-claude-sonnet-4-5',   -- FMAPI endpoint name
  'Summarize in 50 words: ' || article_text,
  modelParameters => named_struct('max_tokens', 200, 'temperature', 0.3)
) AS summary
FROM articles;

-- Query a custom ML model
SELECT ai_query(
  endpoint => 'fraud-detection-model',
  request => named_struct('amount', amount, 'merchant', merchant, 'timestamp', ts),
  returnType => 'STRUCT<is_fraud:BOOLEAN, score:DOUBLE>'
) AS prediction
FROM transactions;

-- Structured output with responseFormat
SELECT ai_query(
  'databricks-claude-sonnet-4-5',   -- FMAPI endpoint name
  'Extract key details: ' || text,
  responseFormat => 'STRUCT<topic:STRING, entities:ARRAY<STRING>, sentiment:STRING>'
) AS structured
FROM documents;
```

---

### 7. Text Generation: `ai_gen`

📖 [ai_gen reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_gen)

**Purpose:** Generate text responses from prompts using the workspace's default model.

**When to use:**
- Generate product descriptions, email subjects, or marketing copy
- Create personalized messages at scale
- Answer questions from data context
- Simple prompt-based generation without needing model selection

**Best practices:**
- Concatenate data columns into the prompt for context-aware generation
- Use `ai_query` instead when you need model selection, parameters, or structured output
- Apply `LIMIT` during development — generation is compute-intensive

```sql
SELECT
  product_name,
  ai_gen('Write a 50-word product description for: ' || product_name || '. Features: ' || features) AS description
FROM products
LIMIT 100;
```

---

### 8. Summarization: `ai_summarize`

📖 [ai_summarize reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_summarize)

**Purpose:** Generate concise summaries of text.

**When to use:**
- Create article or document summaries
- Generate executive summaries from reports
- Condense long-form content for preview cards
- Build summary columns in analytics tables

**Best practices:**
- Use `max_words` parameter to control summary length (default: 50, 0 = no limit)
- For document summarization, first parse with `ai_parse_document`, then flatten to text, then summarize
- Use `ai_query` with a custom prompt when you need more control over summarization style

```sql
SELECT
  article_id,
  ai_summarize(full_text, 100) AS summary
FROM news_articles;
```

---

### 9. Sentiment Analysis: `ai_analyze_sentiment`

📖 [ai_analyze_sentiment reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_analyze_sentiment)

**Purpose:** Detect sentiment in text.

**When to use:**
- Analyze customer feedback and reviews
- Monitor brand sentiment across channels
- Categorize support tickets by urgency/tone
- Track sentiment trends over time

**Best practices:**
- Returns one of: `'positive'`, `'negative'`, `'neutral'`, `'mixed'`
- For more nuanced classification, use `ai_classify` with custom sentiment labels
- Combine with `ai_extract` to extract topics AND analyze sentiment

```sql
SELECT
  review_id,
  ai_analyze_sentiment(review_text) AS sentiment,
  ai_classify(review_text, '["product_quality", "shipping", "customer_service", "pricing"]',
    MAP('version', '2.1')) AS topic
FROM customer_reviews;
```

---

### 10. Semantic Similarity: `ai_similarity`

📖 [ai_similarity reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_similarity)

**Purpose:** Compute semantic similarity between two texts.

**When to use:**
- Find duplicate or near-duplicate records
- Fuzzy entity matching (company names, product names)
- Content deduplication
- Semantic search ranking

**Best practices:**
- Returns `FLOAT` from 0 to 1 (1.0 = identical)
- Scores are relative — use for ranking, not absolute thresholds
- Avoid large `CROSS JOIN` operations — use pre-filtering or blocking strategies
- For large-scale similarity search, use [AI Search](https://docs.databricks.com/aws/en/ai-search/ai-search) (formerly Vector Search) indexes instead

```sql
-- Find similar company names
SELECT
  a.company_name AS source,
  b.company_name AS match,
  ai_similarity(a.company_name, b.company_name) AS score
FROM companies a JOIN companies b ON a.id < b.id
WHERE ai_similarity(a.company_name, b.company_name) > 0.85;
```

---

### 11. Grammar Correction: `ai_fix_grammar`

📖 [ai_fix_grammar reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_fix_grammar)

**Purpose:** Correct grammatical errors in text.

**When to use:**
- Clean user-generated content before analysis
- Standardize text quality in datasets
- Prepare text for downstream NLP tasks
- Improve data quality in imported datasets

```sql
SELECT
  ai_fix_grammar(user_comment) AS cleaned_comment
FROM user_feedback;
```

---

### 12. Translation: `ai_translate`

📖 [ai_translate reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_translate)

**Purpose:** Translate text between supported languages.

**When to use:**
- Localize content for international markets
- Translate customer feedback for analysis
- Create multilingual datasets
- Normalize multilingual data to a single language

**Supported languages:** English (en), German (de), French (fr), Italian (it), Portuguese (pt), Hindi (hi), Spanish (es), Thai (th)

```sql
SELECT
  product_id,
  ai_translate(description, 'es') AS description_es,
  ai_translate(description, 'fr') AS description_fr
FROM products;
```

---

### 13. Time Series Forecasting: `ai_forecast`

📖 [ai_forecast reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_forecast)

**Purpose:** Forecast future values from historical time series data.

**When to use:**
- Revenue and sales forecasting
- Demand planning and inventory optimization
- Capacity planning
- Any time-series prediction task

**Best practices:**
- Always pass explicit `version` (`'2'` for v2, `'1'` for v1)
- Use Version 2 when available — supports covariates, holiday effects, non-negative forecasts
- Ensure regular time intervals in input data
- Coalesce known zeros; preserve genuine NULLs
- Use `group_col` for multi-series forecasting
- Use `prediction_interval_width` for confidence bands

```sql
SELECT * FROM ai_forecast(
  TABLE(daily_sales),
  horizon => '2027-03-31',
  time_col => 'ds',
  value_col => 'revenue',
  group_col => 'region',
  holiday_region => 'US',
  positive_only => true,
  version => '2'
);
```

---

### 14. RAG Preparation: `ai_prep_search` (Beta)

📖 [ai_prep_search reference](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_prep_search)

**Purpose:** Transform parsed documents into semantic chunks for AI Search indexing.

**When to use:**
- Preparing documents for retrieval-augmented generation (RAG)
- Building knowledge bases from parsed documents
- Creating searchable document repositories

```sql
SELECT ai_prep_search(parsed_content) AS chunks
FROM parsed_documents;
```

---

## Composability: Chaining AI Functions Together

The power of Databricks AI functions comes from their composability. Functions accept each other's output, enabling multi-stage pipelines.

### Composability Matrix

| Producer (output) → Consumer (input) | `ai_classify` | `ai_extract` | `ai_enrich` | `ai_query` | `ai_summarize` |
|---|---|---|---|---|---|
| `ai_parse_document` (VARIANT) | ✅ Direct | ✅ Direct | ✅ Direct | ⚠️ Flatten first | ⚠️ Flatten first |
| `ai_extract` (VARIANT) | — | — | ✅ Direct | ⚠️ Stringify | — |
| `ai_classify` (VARIANT) | — | — | — | ⚠️ Stringify | — |
| Raw text (STRING) | ✅ Direct | ✅ Direct | ✅ Direct | ✅ Direct | ✅ Direct |

**Key rules:**
- `ai_classify` and `ai_extract` accept `VARIANT` from `ai_parse_document` directly — do NOT flatten to string
- `ai_query` and `ai_summarize` require `STRING` — flatten parsed VARIANT to text first
- `ai_enrich` accepts both `STRING` and `VARIANT` (including from `ai_extract`)
- Always materialize intermediate results to Delta tables between stages

### Common Composition Patterns

#### Pattern 1: Parse → Classify → Extract (IDP Pipeline)
The most common IDP pattern. See the "End-to-End IDP Solution" section below.

#### Pattern 2: Parse → Extract → Enrich
Extract fields from documents, then enrich with external knowledge:
```sql
WITH extracted AS (
  SELECT path, ai_extract(parsed_content, :schema, MAP('version', '2.1')) AS result
  FROM parsed_documents
)
SELECT
  path,
  result:response.company_name.value::STRING AS company,
  ai_enrich(
    result:response.company_name.value::STRING,
    '["industry", "headquarters", "employee_count"]',
    knowledge_sources => PARSE_JSON('[{"type": "web_search", "config": {}}]')
  ) AS enriched
FROM extracted;
```

#### Pattern 3: Classify → Sentiment + Extract
Route by type and analyze simultaneously:
```sql
SELECT
  ticket_id,
  ai_classify(description, :labels, MAP('version', '2.1')) AS category,
  ai_analyze_sentiment(description) AS sentiment,
  ai_extract(description, :schema, MAP('version', '2.1')) AS details
FROM support_tickets;
```

#### Pattern 4: Parse → Summarize + Extract
Summarize documents while also extracting structured fields:
```sql
WITH parsed AS (
  SELECT path, ai_parse_document(content, MAP('version', '2.0')) AS parsed_content
  FROM READ_FILES(:volume_path, format => 'binaryFile')
),
text_content AS (
  SELECT path, parsed_content,
    concat_ws('\n', transform(try_cast(parsed_content:document:elements AS ARRAY<VARIANT>),
      e -> try_cast(e:content AS STRING))) AS full_text
  FROM parsed WHERE is_variant_null(parsed_content:error_status)
)
SELECT
  path,
  ai_summarize(full_text, 200) AS summary,
  ai_extract(parsed_content, :schema, MAP('version', '2.1')) AS structured_data
FROM text_content;
```

#### Pattern 5: Mask → Analyze (Privacy-Safe Analytics)
Redact PII before analysis:
```sql
SELECT
  ticket_id,
  ai_mask(description, array('person', 'email', 'phone', 'ssn')) AS safe_text,
  ai_analyze_sentiment(description) AS sentiment,
  ai_classify(description, :labels, MAP('version', '2.1')) AS category
FROM support_tickets;
```

---

## End-to-End IDP Solution: Unstructured → Structured → Queryable

This is the complete pattern for turning unstructured documents into structured, queryable Delta tables using `ai_parse_document` → `ai_classify` → `ai_extract`.

### Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                                                                                 │
│  UC Volume          BRONZE              SILVER                   GOLD           │
│  (raw files)        (binary)            (parsed + classified)    (extracted)    │
│                                                                                 │
│  PDFs ────────▶ raw_documents ──▶ parsed_documents ──▶ classified_docs          │
│  DOCXs           (READ_FILES/     (ai_parse_document)  (ai_classify)            │
│  Images          Auto Loader)                                                   │
│  PPTs                                                    ├──▶ gold_invoices     │
│                                                          │    (ai_extract)      │
│                                                          ├──▶ gold_contracts    │
│                                                          │    (ai_extract)      │
│                                                          └──▶ gold_receipts     │
│                                                               (ai_extract)      │
│                                                                                 │
│  Each document type gets its own extraction schema and gold table               │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Step 1: Bronze — Ingest Raw Documents

```python
from pyspark.sql import functions as F

CATALOG, SCHEMA = "<catalog>", "<schema>"
FQ = f"{CATALOG}.{SCHEMA}"
SOURCE_PATH = "/Volumes/<catalog>/<schema>/<volume>/"

# Batch ingest
raw_df = (
    spark.read.format("binaryFile")
    .load(SOURCE_PATH)
    .select(
        F.col("path"),
        F.col("content"),
        F.col("modificationTime").alias("file_modified_at"),
        F.col("length").alias("file_size_bytes"),
    )
)
raw_df.write.mode("overwrite").saveAsTable(f"{FQ}.raw_documents")
```

### Step 2: Silver — Parse Documents

```python
parsed_df = (
    spark.table(f"{FQ}.raw_documents")
    .select(
        F.col("path"),
        F.expr("ai_parse_document(content, MAP('version', '2.0'))").alias("parsed_content"),
    )
)
# CRITICAL: Materialize to avoid re-invoking on re-runs
parsed_df.write.mode("overwrite").saveAsTable(f"{FQ}.parsed_documents")
```

### Step 3: Silver — Classify Documents

```python
import json

CLASSIFICATION_LABELS = json.dumps({
    "invoice": "Billing documents with line items, totals, and payment terms",
    "contract": "Legal agreements with terms, obligations, and signatures",
    "receipt": "Proof of payment or purchase confirmation",
    "correspondence": "Letters, memos, or general business communication",
})

INSTRUCTIONS = "Classify business documents by primary type. Focus on content, not filenames."
INSTRUCTIONS_SQL = INSTRUCTIONS.replace("'", "''")

classified_df = (
    spark.table(f"{FQ}.parsed_documents")
    .filter("is_variant_null(parsed_content:error_status)")  # Filter parse errors
    .select(
        F.col("path"),
        F.col("parsed_content"),
        F.expr(f"""
            ai_classify(
                parsed_content,
                '{CLASSIFICATION_LABELS}',
                MAP('version', '2.1',
                    'instructions', '{INSTRUCTIONS_SQL}',
                    'enableConfidenceScores', 'true')
            )
        """).alias("classification"),
    )
    .select(
        F.col("path"),
        F.col("parsed_content"),
        F.col("classification"),
        F.expr("classification:response[0].value::STRING").alias("document_type"),
        F.expr("classification:response[0].confidence_score::DOUBLE").alias("classification_confidence"),
    )
)
classified_df.write.mode("overwrite").saveAsTable(f"{FQ}.classified_documents")
```

### Step 4: Gold — Type-Specific Extraction

```python
EXTRACTION_SCHEMAS = {
    "invoice": json.dumps({
        "invoice_id": {"type": "string", "description": "Unique invoice identifier"},
        "vendor_name": {"type": "string", "description": "Legal vendor name"},
        "total_amount": {"type": "number", "description": "Final total in USD after tax"},
        "due_date": {"type": "string", "description": "Payment due date YYYY-MM-DD"},
        "line_items": {
            "type": "array",
            "description": "All invoiced products or services",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "quantity": {"type": "integer"},
                    "unit_price": {"type": "number"},
                }
            }
        },
    }),
    "contract": json.dumps({
        "contract_id": {"type": "string", "description": "Contract reference number"},
        "parties": {
            "type": "array", "description": "Contracting parties",
            "items": {"type": "object", "properties": {
                "name": {"type": "string"}, "role": {"type": "string"}}}
        },
        "effective_date": {"type": "string", "description": "Start date YYYY-MM-DD"},
        "term_length": {"type": "string", "description": "Duration of agreement"},
        "total_value": {"type": "number", "description": "Total contract value USD"},
    }),
    "receipt": json.dumps({
        "receipt_id": {"type": "string", "description": "Receipt or transaction number"},
        "merchant_name": {"type": "string", "description": "Business that issued receipt"},
        "total_paid": {"type": "number", "description": "Total amount paid in USD"},
        "payment_method": {"type": "enum", "labels": ["cash", "credit_card", "debit_card", "wire", "check", "other"]},
        "transaction_date": {"type": "string", "description": "Date of purchase YYYY-MM-DD"},
    }),
}

EXTRACTION_INSTRUCTIONS = {
    "invoice": "These are vendor invoices. Extract the final total, not subtotals.",
    "contract": "These are legal agreements. Extract all named parties and their roles.",
    "receipt": "These are purchase receipts. Extract the total paid amount.",
}

classified = spark.table(f"{FQ}.classified_documents")

for doc_type, schema in EXTRACTION_SCHEMAS.items():
    schema_sql = schema.replace("'", "''")
    instr_sql = EXTRACTION_INSTRUCTIONS[doc_type].replace("'", "''")

    gold_df = (
        classified
        .filter(F.col("document_type") == doc_type)
        .filter(F.col("classification_confidence") >= 0.7)  # Route low-confidence to review
        .select(
            F.col("path"),
            F.col("document_type"),
            F.expr(f"""
                ai_extract(
                    parsed_content,
                    '{schema_sql}',
                    MAP('version', '2.1',
                        'instructions', '{instr_sql}',
                        'enableCitations', 'true',
                        'enableConfidenceScores', 'true')
                )
            """).alias("extracted"),
        )
    )
    gold_df.write.mode("overwrite").saveAsTable(f"{FQ}.gold_{doc_type}s")
    print(f"Wrote gold_{doc_type}s")
```

### Step 5: Query Structured Data

Now the gold tables are fully queryable with standard SQL:

```sql
-- Query invoices
SELECT
  path,
  extracted:response.invoice_id.value::STRING AS invoice_id,
  extracted:response.vendor_name.value::STRING AS vendor,
  extracted:response.total_amount.value::DOUBLE AS total,
  extracted:response.due_date.value::STRING AS due_date
FROM gold_invoices
WHERE extracted:response.total_amount.value::DOUBLE > 10000
ORDER BY total DESC;

-- Aggregate across document types
SELECT
  document_type,
  COUNT(*) AS doc_count,
  AVG(extracted:response.total_amount.value::DOUBLE) AS avg_amount
FROM gold_invoices
GROUP BY document_type;

-- Join with other business tables
SELECT
  i.extracted:response.vendor_name.value::STRING AS vendor,
  i.extracted:response.total_amount.value::DOUBLE AS invoice_total,
  v.vendor_category,
  v.payment_terms_days
FROM gold_invoices i
JOIN vendor_master v ON i.extracted:response.vendor_name.value::STRING = v.vendor_name;
```

---

## Building Agents on Databricks: Current Paths

> **Legacy: don't use for new builds.** Knowledge Assistant and Supervisor Agent are legacy agent offerings. The docs say: "Legacy agent offerings are earlier Databricks agent products that are no longer best practice for building agents. They remain documented so that you can maintain and migrate existing agents. Don't use them for new agents." The Supervisor API reached end of life on September 30, 2026.
>
> 📖 [Legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/) · [Knowledge Assistant (legacy)](https://docs.databricks.com/aws/en/agents/agent-bricks/knowledge-assistant) · [Supervisor Agent (legacy)](https://docs.databricks.com/aws/en/agents/agent-bricks/multi-agent-supervisor) · [Supervisor API (end of life)](https://docs.databricks.com/aws/en/agents/agent-bricks/supervisor-api)
>
> This skill does not carry SDK code for creating or tuning Knowledge Assistant or Supervisor Agent (`w.knowledge_assistants`, `w.supervisor_agents`). If a customer already runs one, use the legacy pages above to maintain it, and plan a migration to the paths below.

### Legacy offering → what to use instead

Taken from the [Legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/) page. Check the page before each build, because the list changes.

| Legacy offering | Use instead |
|---|---|
| Knowledge Assistant | [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/) for low-code agents over your documents and data. In code, an [Agent Bricks CLI](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) agent with a retrieval tool |
| Supervisor Agent / custom multi-agent system | Genie Agents for low-code agents. To coordinate multiple agents in code, use the Agent Bricks CLI and add Genie Agents as tools (`agentbricks tools add genie-agent <space-id>`) |
| Supervisor API (deprecated, end of life) | Write your own agent loop and deploy it with the Agent Bricks CLI ([Deploy agents](https://docs.databricks.com/aws/en/agents/deploy/)) |
| Custom LLM agent | AI Functions, such as [`ai_query`](https://docs.databricks.com/aws/en/sql/language-manual/functions/ai_query) |
| AI Playground (for building/testing agents) | `agentbricks dev` to run the agent locally |
| Managed memory stores (legacy, UC securable) and self-managed Lakebase memory | Mason agent memory and agent sessions ([Agent memory](https://docs.databricks.com/aws/en/agents/agent-memory/managed-memory) · [Agent sessions](https://docs.databricks.com/aws/en/agents/agent-memory/managed-sessions)) |

**Not legacy:** [Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/) endpoints are current, for models, Foundation Model APIs, A/B traffic and the skill's `agents.deploy()` path. The Legacy page lists only one Model Serving item: the agent-authoring guide [Author an agent and deploy it on Model Serving](https://docs.databricks.com/aws/en/agents/custom-agents/model-serving/author-agent-model-serving). Even that page carries a note, not a legacy banner, saying the CLI is recommended for *new agents*. So default new agents to the CLI, and keep `agents.deploy()` as a supported alternative ([migration guide](https://docs.databricks.com/aws/en/agents/custom-agents/migrate-agent-to-apps) if a customer wants to move). The Agent Bricks IDP agents are also current: [Document Parsing](https://docs.databricks.com/aws/en/agents/agent-bricks/document-parsing), [Information Extraction](https://docs.databricks.com/aws/en/agents/agent-bricks/info-extraction) and [Classification](https://docs.databricks.com/aws/en/agents/agent-bricks/classification). New agents still default to the Agent Bricks CLI.

### Which path to use

| Need | Recommendation |
|---|---|
| Document or table Q&A, no code | **Genie Agents** ([docs](https://docs.databricks.com/aws/en/genie-agents/)) |
| Multi-domain orchestration (data + documents + custom logic) | **Agent Bricks CLI** agent. Bind Genie Agents, Genie One, UC functions and MCP servers as tools (see below) |
| Custom tool logic (API calls, calculations) | **Agent Bricks CLI** agent (LangGraph or OpenAI framework) + UC Functions or Python tools |
| Multi-turn conversations with state | **Agent Bricks CLI** agent with Mason agent sessions and memory (`agentbricks sessions bind`, `agentbricks memory bind`) |
| Complex RAG with custom retrieval logic | **Agent Bricks CLI** agent with a custom retrieval tool |
| Batch parsing, classification or extraction of documents | **Agent Bricks IDP agents** (Document Parsing, Information Extraction, Classification) or SQL AI functions to build. [AI Function tasks in Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) (Beta) for scheduled runs. See [agentbricks-idp.md](agentbricks-idp.md) |
| A custom text task on rows (summarize, rewrite, score) | `ai_query` or a task-specific AI function, run as a job |

### Orchestrating multiple agents and tools with the Agent Bricks CLI

📖 [Agent Bricks CLI](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) · [What is Agent Bricks?](https://docs.databricks.com/aws/en/agents/concepts/) · [MCP tools](https://docs.databricks.com/aws/en/agents/mcp-tools/)

A supervisor-style agent is now a CLI project whose tools are the other agents and data sources. These commands were checked against `agentbricks` 0.3.0 `tools add --help` and the `agent.toml` they write (Nov 2026). The CLI is in Beta, so re-run `agentbricks tools add --help` if a command fails:

```bash
agentbricks init --framework langgraph my-agent && cd my-agent
agentbricks tools add genie-agent <32-char-space-id> --name sales   # one Genie Agent (space) as a tool
agentbricks tools add genie-one                        # workspace-wide Genie One (preferred, works offline)
agentbricks tools add uc-function main.finance.lookup_invoice
agentbricks tools add mcp system.ai.dbsql              # specific SQL queries
agentbricks tools add mcp system.ai.web_search
agentbricks tools list --kind mcp
agentbricks dev                                        # local test, port 8000
agentbricks deploy my-agent                            # Databricks App named agent-bricks-my-agent (Agent Runtime)
```

What those commands write to `agent.toml` (captured from CLI 0.3.0):

```toml
[[tools]]
id = "sales"
auth = "user"                       # default; --auth app runs as the app service principal
source = {kind = "genie_agent", space_id = "<32-char-space-id>"}

[[tools]]
id = "genie_one"
auth = "user"
source = {kind = "genie_one"}

[[tools]]
id = "lookup_invoice"               # runs as the app service principal
source = {kind = "uc_function", function = "main.finance.lookup_invoice"}
```

**Genie One: use `agentbricks tools add genie-one`.** The [concepts page](https://docs.databricks.com/aws/en/agents/concepts/) and the CLI's own help both show it. It writes a native `genie_one` binding with no workspace call. The [CLI page](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) also lists `agentbricks tools add mcp system.ai.genie_one_mcp`, which binds Genie One as a generic managed MCP service and validates it against the workspace when you add it. Use that form only if you specifically want the MCP binding. It writes `id = "genie_one_mcp"`, `auth = "user"`, `source = {kind = "mcp", service = "system.ai.genie_one_mcp"}` (verified against a workspace).

Quality levers for an orchestrator written in code. These replace the Supervisor Agent "examples & guidelines" workflow:
1. **Tool descriptions decide routing.** Say what each tool covers and what it doesn't, use the words end users use, and tell overlapping tools apart explicitly.
2. **The system prompt defines planning and synthesis:** persona, when to call several tools, citation expectations, and fallback behavior. Version it in the Prompt Registry ([prompt-versioning.md](prompt-versioning.md)).
3. **Routing evaluation:** put "which tool should answer this" cases in the evaluation dataset and score them with MLflow ([evaluation-monitoring.md](evaluation-monitoring.md), [online-evaluation.md](online-evaluation.md)).
4. **Permissions:** Genie and MCP tools default to `auth = "user"`, so they run as the signed-in end user and enforce that user's UC permissions. Tools added with `--auth app`, and every `uc_function` tool, run as the app's service principal, so grant it access to each Genie Agent, function and table it needs.

---

## Custom-Built Agents: Best Practices

### Custom Agent with AI Functions as UC Tools

Wrap AI functions as UC Functions to give your agent IDP capabilities:

```sql
-- Document parsing tool
CREATE OR REPLACE FUNCTION catalog.schema.parse_document(doc_path STRING)
RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Parses a document and returns structured content with layout information.'
RETURN (
    SELECT to_json(ai_parse_document(content, MAP('version', '2.0')))
    FROM read_files(doc_path, format => 'binaryFile') LIMIT 1
);

-- Classification tool
CREATE OR REPLACE FUNCTION catalog.schema.classify_document(content STRING)
RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Classifies a document into business categories.'
RETURN (
    SELECT to_json(ai_classify(content, '{
        "invoice": "Billing documents with line items and totals",
        "contract": "Legal agreements with terms and signatures",
        "receipt": "Proof of payment or purchase confirmation"
    }', MAP('version', '2.1')))
);

-- Extraction tool
CREATE OR REPLACE FUNCTION catalog.schema.extract_invoice(invoice_text STRING)
RETURNS STRING   -- VARIANT is unsupported as an agent tool return type; return JSON text
COMMENT 'Extracts structured fields from invoice documents.'
RETURN (
    SELECT to_json(ai_extract(invoice_text, '{
        "invoice_id": {"type": "string", "description": "Invoice number"},
        "vendor": {"type": "string", "description": "Vendor legal name"},
        "total": {"type": "number", "description": "Total amount USD"},
        "due_date": {"type": "string", "description": "Due date YYYY-MM-DD"}
    }', MAP('version', '2.1')))
);

-- PII masking tool
CREATE OR REPLACE FUNCTION catalog.schema.redact_pii(text STRING)
RETURNS STRING
COMMENT 'Masks personally identifiable information in text.'
RETURN ai_mask(text, array('person', 'email', 'phone', 'ssn', 'address'));

-- Sentiment analysis tool
CREATE OR REPLACE FUNCTION catalog.schema.analyze_sentiment(text STRING)
RETURNS STRING
COMMENT 'Analyzes sentiment of text as positive, negative, neutral, or mixed.'
RETURN ai_analyze_sentiment(text);
```

Add to your agent's tool list:
```python
UC_FUNCTIONS = [
    f"{FQ}.parse_document",
    f"{FQ}.classify_document",
    f"{FQ}.extract_invoice",
    f"{FQ}.redact_pii",
    f"{FQ}.analyze_sentiment",
]
```

### Combining Genie Agents, AI Functions and Custom Logic

Use an Agent Bricks CLI agent as the orchestration layer. It replaces the legacy Supervisor Agent pattern:

```
┌──────────────────────────────────────────────────┐
│   Agent Bricks CLI agent (agent.toml + agent.py) │
│   deployed to Agent Runtime with agentbricks     │
│   deploy. Routing = tool descriptions + prompt   │
│                                                  │
│  ┌───────────────┐   ┌────────────────────────┐  │
│  │ Genie Agent(s) │   │ Genie One MCP /        │  │
│  │ (tables, docs) │   │ DBSQL MCP              │  │
│  └───────────────┘   └────────────────────────┘  │
│                                                  │
│  ┌───────────────┐   ┌────────────────────────┐  │
│  │ UC Functions   │   │ Python tools           │  │
│  │ (ai_extract,   │   │ (retrieval, APIs,      │  │
│  │  ai_classify)  │   │  calculations)         │  │
│  └───────────────┘   └────────────────────────┘  │
└──────────────────────────────────────────────────┘
          ▲ reads gold tables produced by
┌──────────────────────────────────────────────────┐
│ Lakeflow Job: AI Function tasks                  │
│ ai_parse_document → ai_classify → ai_extract     │
│ (incremental, scheduled; see agentbricks-idp.md) │
└──────────────────────────────────────────────────┘
```

Batch document work belongs in the job, not in the agent loop. The agent reads the gold tables (through Genie or SQL), and it calls AI functions as tools only for documents it gets during a conversation.

---

## Cross-Cutting Best Practices

### Performance & Cost
1. **Materialize aggressively** — write to Delta tables after every AI function call
2. **Filter errors early** — check `error_status`/`error_message` between stages
3. **Process in batch** — use Spark DataFrames, not one-at-a-time API calls
4. **Incremental processing**: for production document pipelines, use [AI Function tasks in Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) (Beta). Each run processes only new, changed or deleted files and rows. Otherwise use Auto Loader or merge
5. **Pin versions** — always specify `version` in options for reproducibility
6. **Use LIMIT in dev** — test on small samples before scaling

### Quality
1. **Rich descriptions everywhere** — label descriptions, schema field descriptions, instructions
2. **One schema per document type** — don't fold multiple types into superset schemas
3. **Enable confidence scores** — route uncertain results to human review
4. **Enable citations** — for auditability and debugging
5. **Test iteratively** — validate on samples, fix earliest failures first

### Security & Compliance
1. **Apply `ai_mask` early** — redact PII before storing in downstream tables
2. **Use UC governance** — all tables, functions, and endpoints are Unity Catalog governed
3. **Audit with citations** — `ai_extract` v2.1 citations provide provenance trails
4. **Access control**: Genie/MCP tools in a CLI agent default to the end user's identity (`auth = "user"`). `--auth app` tools and `uc_function` tools run as the app service principal, so grant that principal only what it needs

### Documentation-First
Always call `docSearch` for the specific AI function before generating code. The code in this skill is a known-good snapshot, but the docs are always more current. API signatures and options change across versions.