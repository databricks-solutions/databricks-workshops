# AI Function Quality: Instructions, Labels & Schemas (+ agent quality loop)

> Part of the [databricks-ai-agent-demo-blueprint](SKILL.md) skill.

> Knowledge Assistant and Supervisor Agent tuning isn't covered: both are [legacy agent offerings](https://docs.databricks.com/aws/en/agents/legacy/). For new builds use [Genie Agents](https://docs.databricks.com/aws/en/genie-agents/) (low-code) or the [Agent Bricks CLI](https://docs.databricks.com/aws/en/agents/custom-agents/agent-bricks-cli) (code); orchestrator quality levers are in [ai-functions-guide.md](ai-functions-guide.md#orchestrating-multiple-agents-and-tools-with-the-agent-bricks-cli).

AI functions (`ai_classify`, `ai_extract`) improve through **natural-language configuration**: label descriptions, schema field descriptions and the `instructions` option. No retraining is required. The same settings apply when the functions run as [AI Function tasks in Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/tasks/ai-functions/) (`inline_labels`, `schema`, `instructions`). Note: on a job task, a settings change applies only to inputs processed after the change. To reprocess everything, enter a new output table name.

📖 [ai_classify](https://docs.databricks.com/sql/language-manual/functions/ai_classify) · [ai_extract](https://docs.databricks.com/sql/language-manual/functions/ai_extract) · [Information Extraction: evaluate and improve quality](https://docs.databricks.com/aws/en/agents/agent-bricks/info-extraction)

### AI Function Instructions & Labels Best Practices

The `instructions` and label/schema design for `ai_classify` and `ai_extract` are the primary quality levers for IDP pipelines.

#### ai_classify: Instructions & Label Design

**Label format hierarchy (best → worst accuracy):**
1. JSON object with descriptions (best): `'{"billing_error": "Payment, invoice, or refund issues", ...}'`
2. JSON array (acceptable for self-explanatory labels): `'["urgent", "not_urgent"]'`

**Label description best practices:**
- Keep descriptions concise (about 10–200 chars that explain the category boundary; the hard limit is 1,000 chars)
- Describe what IS in the category, not just the name: `"product_defect": "Any malfunction, bug, breakage, or quality issue with the physical product"`
- Differentiate close labels explicitly: `"billing_error": "Payment processing failures, incorrect charges, refund requests"` vs `"account_issue": "Login failures, password resets, account lockouts, profile changes"`
- Use domain vocabulary from your actual documents, not generic terms

**Instructions best practices (≤20,000 chars):**
- Frame the task: `"Classify SEC-filed legal agreements by their primary contractual purpose."`
- Specify tie-breaking rules: `"When a document fits multiple categories, classify by the primary obligation, not ancillary clauses."`
- Note input characteristics: `"Inputs are customer support emails that may contain multiple issues. Pick the one they care most about."`
- Warn about known pitfalls: `"Filenames may be misleading — classify based on content, not filename."`

**Version and options:**
- Always use v2.1: `MAP('version', '2.1')`
- Enable confidence scores for routing to human review: `MAP('version', '2.1', 'enableConfidenceScores', 'true')`
- Enable rationales for debugging: `MAP('version', '2.1', 'enableRationales', 'true')`
- Use `multilabel` only when content genuinely belongs to multiple categories

#### ai_extract: Schema & Instructions Design

**Schema format hierarchy (best → worst accuracy):**
1. Advanced schema with types + descriptions (best): `'{"field": {"type": "string", "description": "..."}}'`
2. Simple field name array (acceptable for obvious fields): `'["name", "date", "amount"]'`

**Schema description best practices:**
- Describe the expected format: `"invoice_date": {"type": "string", "description": "Date in YYYY-MM-DD format"}`
- Describe what to look for: `"total_amount": {"type": "number", "description": "Final total after tax and discounts, in USD"}`
- Use `enum` type with `labels` for constrained values: `"status": {"type": "enum", "labels": ["active", "terminated", "pending"]}`
- For arrays, describe the expected items: `"line_items": {"type": "array", "description": "All invoiced products or services", "items": {...}}`

**Instructions best practices:**
- Describe the document domain: `"These are vendor invoices from the accounts payable system."`
- Specify extraction rules: `"Extract the final total, not subtotals. If multiple currencies appear, convert to USD."`
- Handle missing data: `"If a field is not present in the document, return null. Do not infer values."`
- Note structural hints: `"The contract number is typically in the header or first paragraph."`

**Critical schema rules (user-schema format; only the keywords `type`, `description`, `properties`, `items`, `labels`):**
- Allowed types: `string`, `integer`, `number`, `boolean`, `enum`, `array`, `object`
- No SQL types (`STRING`, `BIGINT`, `DECIMAL`). No other JSON Schema keywords: `required` fails with "Unsupported keyword 'required'"
- No `required` arrays — all declared fields are implicitly required-and-nullable
- Max 256 properties, max depth 12, no nested arrays
- Always use v2.1: `MAP('version', '2.1')`
- Enable citations for auditability: `MAP('version', '2.1', 'enableCitations', 'true')`
- Enable confidence for routing low-confidence extractions to review: `MAP('version', '2.1', 'enableConfidenceScores', 'true')`

#### Per-Document-Type Extraction (Gold Layer Pattern)

Each document class should get its own extraction schema and gold table. Do NOT fold multiple document types into one superset schema — this asks every document for fields it cannot have, produces nulls that obscure real extraction failures, and re-bills all types when one schema changes.

```python
# Good: separate schemas per document type
EXTRACTION_SCHEMAS = {
    "invoice": json.dumps({
        "invoice_id": {"type": "string", "description": "Unique invoice number"},
        "vendor_name": {"type": "string", "description": "Legal vendor name"},
        "total_amount": {"type": "number", "description": "Final total in USD after tax"},
        "due_date": {"type": "string", "description": "Payment due date YYYY-MM-DD"},
    }),
    "contract": json.dumps({
        "contract_id": {"type": "string", "description": "Contract reference number"},
        "parties": {"type": "array", "description": "All contracting parties",
                   "items": {"type": "object", "properties": {
                       "name": {"type": "string"}, "role": {"type": "string"}}}},
        "effective_date": {"type": "string", "description": "Start date YYYY-MM-DD"},
        "term_length": {"type": "string", "description": "Duration of the agreement"},
    }),
}

# Each type → its own gold table
for doc_type, schema in EXTRACTION_SCHEMAS.items():
    schema_sql = schema.replace("'", "''")
    gold_df = (
        classified.filter(F.col("document_type") == doc_type)
        .select(
            F.col("path"), F.col("document_type"),
            F.expr(f"ai_extract(parsed_content, '{schema_sql}', MAP('version', '2.1'))").alias("extracted"),
        )
    )
    gold_df.write.mode("overwrite").saveAsTable(f"{FQ}.gold_{doc_type}s")
```

### Quality Improvement Workflow

The iterative quality loop, for AI functions and for custom agents:

1. **Test on a sample.** For AI functions, run on 10 to 20 labeled rows (`LIMIT` in dev). For agents, run `agentbricks dev` and send representative questions.
2. **Find the failures:** wrong label or field (AI functions), wrong tool choice or wrong answer (agent).
3. **Fix the earliest failing stage first** (parse → classify → extract), because downstream errors often come from upstream ones.
4. **Refine label and schema descriptions** for errors on a single label or field.
5. **Refine `instructions` or the agent system prompt** for systemic errors.
6. **Refine tool descriptions** for routing errors in an orchestrator agent.
7. **Re-test** on the same sample, then score against ground truth (a labeled UC table) or with MLflow scorers.
8. **Monitor production:** extraction accuracy benchmarks and confidence-based review (IDP), and scheduled scorers (agents, see [online-evaluation.md](online-evaluation.md)).

**Common quality patterns:**

| Symptom | Fix |
|---|---|
| Orchestrator agent calls the wrong tool | Sharpen tool descriptions (what it covers and what it doesn't); add routing cases to the eval dataset |
| Agent answers beyond its sources | Add to the system prompt: "Only answer from tool results. Say 'I don't know' otherwise." Score with a groundedness scorer |
| ai_classify picks wrong label | Add label descriptions; add domain-specific instructions |
| ai_extract returns nulls for present fields | Improve schema descriptions; add instructions about document structure |
| ai_extract returns wrong format | Specify format in description: `"Date in YYYY-MM-DD format"` |
| Multi-label confusion | Switch to single-label unless content genuinely spans categories |
