-- PII column-mask functions for silver_customers (CONTRACTS 6.2). Unmasked only for members of the
-- account group launchpad_pii_readers. Placeholders: {catalog}, {schema}.
-- Created by bootstrap BEFORE the pipeline's first run; the pipeline attaches them in silver.sql (streaming tables
-- take masks in their definition — ALTER TABLE is not allowed on them). IF NOT EXISTS: a relaunch must not try to
-- replace functions that column masks reference.
CREATE FUNCTION IF NOT EXISTS {catalog}.{schema}.mask_email(email STRING)
RETURN CASE
  WHEN is_account_group_member('launchpad_pii_readers') THEN email
  WHEN email RLIKE '@' THEN concat(left(email, 2), '***@', split_part(email, '@', 2))
END;

CREATE FUNCTION IF NOT EXISTS {catalog}.{schema}.mask_phone(phone STRING)
RETURN CASE
  WHEN is_account_group_member('launchpad_pii_readers') THEN phone
  ELSE concat('***-***-', right(phone, 4))
END;

CREATE FUNCTION IF NOT EXISTS {catalog}.{schema}.mask_street(street STRING)
RETURN CASE
  WHEN is_account_group_member('launchpad_pii_readers') THEN street
  ELSE '*** redacted ***'
END;
