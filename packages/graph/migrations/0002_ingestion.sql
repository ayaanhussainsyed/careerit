-- =============================================================================
-- 0002_ingestion — multi-source ingestion: who the user is, what they connected,
-- what they consented to, what was enumerated, and what each run cost.
--
-- Two independent axes drive everything here:
--   * age_band     -> vocabulary, evidence types, what "progress" means
--   * is_minor     -> consent requirements and which sources are offered at all
-- They are NOT the same axis: a 17-year-old college freshman is a minor, and a
-- 30-year-old returning to university is not.
-- =============================================================================

-- --- who the user is ----------------------------------------------------------
do $$ begin
  create type age_band as enum (
    'high_school',    -- ~14-18, usually a minor
    'college',        -- undergraduate / bootcamp
    'grad',           -- postgraduate / research
    'early_career',   -- 0-3 years working
    'professional'    -- established
  );
exception when duplicate_object then null; end $$;

-- What the person is optimising for. Changes gap ranking and spec generation:
-- 'discover' should not be handed a 48-hour spec for a named job title.
do $$ begin
  create type profile_goal as enum (
    'discover',       -- what am I even good at / interested in
    'admissions',     -- university or programme applications
    'internship',
    'first_job',
    'job_change',
    'promotion',
    'pivot'           -- change of field
  );
exception when duplicate_object then null; end $$;

create table if not exists profile (
  tenant_id      uuid primary key,           -- == Supabase auth user id
  age_band       age_band not null,
  goal           profile_goal not null default 'discover',
  -- Stored as a year only. Full DOB is more personal data than the decision
  -- requires, and the only decision is minor / not minor.
  birth_year     int check (birth_year between 1920 and 2030),
  is_minor       boolean not null default false,
  jurisdiction   text,                       -- ISO 3166-1 alpha-2; drives consent age
  domain_hint    text,                       -- 'software' | 'nursing' | 'marketing' | ...
  display_name   text,
  created_at     timestamptz not null default now(),
  updated_at     timestamptz not null default now()
);

-- --- source catalogue ---------------------------------------------------------
-- The registry lives in code (packages/ingest/registry.py) and is synced into
-- this table so connections can carry a foreign key. Code stays the source of
-- truth; the table exists for referential integrity and for querying.
create table if not exists source_catalog (
  kind             text primary key,          -- 'github', 'gdrive', 'linear', ...
  label            text not null,
  category         text not null,             -- 'code' | 'docs' | 'tracking' | 'comms' | ...
  default_tier     evidence_tier not null,    -- best tier this source can yield
  minor_allowed    boolean not null,           -- offered to minors at all?
  requires_guardian boolean not null default false,
  default_enabled  boolean not null default false,  -- comms sources are opt-in
  scopes           text[] not null default '{}',
  synced_at        timestamptz not null default now()
);

do $$ begin
  create type connection_status as enum (
    'available',      -- offered, not connected
    'consent_pending',
    'connected',
    'error',
    'revoked'
  );
exception when duplicate_object then null; end $$;

create table if not exists source_connection (
  id            uuid primary key default gen_random_uuid(),
  tenant_id     uuid not null references profile(tenant_id) on delete cascade,
  source_kind   text not null references source_catalog(kind),
  status        connection_status not null default 'available',
  -- Credentials are NEVER stored here. This is a pointer to a Managed Agents
  -- vault; the secret is substituted at egress and never enters a sandbox.
  vault_id      text,
  credential_id text,
  scopes        text[] not null default '{}',
  account_label text,                        -- 'ayaan@school.edu' — shown in the UI
  connected_at  timestamptz,
  last_synced_at timestamptz,
  last_error    text,
  constraint source_connection_unique unique (tenant_id, source_kind)
);

-- --- consent ledger -----------------------------------------------------------
-- Append-only. A revocation is a new row, not an update, so the history of what
-- was permitted when survives — which is the point of a consent record.
do $$ begin
  create type consent_action as enum ('granted', 'revoked');
exception when duplicate_object then null; end $$;

create table if not exists consent_event (
  id              bigserial primary key,
  tenant_id       uuid not null references profile(tenant_id) on delete cascade,
  source_kind     text not null references source_catalog(kind),
  action          consent_action not null,
  purpose         text not null,             -- plain-language statement shown to the user
  scopes          text[] not null default '{}',
  -- Guardian fields are required when the profile is a minor and the source
  -- demands it. Verification method is recorded, not just a checkbox.
  guardian_email      text,
  guardian_verified_at timestamptz,
  guardian_method     text,                  -- 'email_link' | 'school_roster' | ...
  actor           text not null,             -- 'user' | 'guardian' | 'admin'
  at              timestamptz not null default now(),
  ip_hash         text,                      -- hashed, for the audit trail only
  notes           jsonb not null default '{}'::jsonb
);
create index if not exists consent_event_lookup
  on consent_event (tenant_id, source_kind, at desc);

-- --- artifact index -----------------------------------------------------------
-- Stage 1 of the funnel writes here: METADATA ONLY, thousands of rows, and none
-- of it ever enters a model's context window. Extraction later reads a handful
-- of these by id. `raw_ref` is a pointer back to the source system; artifact
-- bodies are deliberately not stored.
do $$ begin
  create type artifact_stage as enum (
    'enumerated',     -- listed from the source
    'filtered_out',   -- dropped by deterministic rules (stage 2), no LLM cost
    'triaged_out',    -- dropped by the cheap classifier (stage 3)
    'selected',       -- survived to extraction
    'extracted',      -- evidence produced
    'failed'
  );
exception when duplicate_object then null; end $$;

create table if not exists artifact_index (
  id                 uuid primary key default gen_random_uuid(),
  tenant_id          uuid not null references profile(tenant_id) on delete cascade,
  source_kind        text not null references source_catalog(kind),
  source_id          text not null,          -- stable id within the source system
  external_url       text,
  title              text not null default '',
  mime_type          text,
  -- Corroboration signals. These are what make a self-authored document Tier C
  -- instead of Tier D: the platform produced them, the user cannot forge them.
  authored_by_user   boolean,
  collaborator_count int,
  revision_count     int,
  first_touched_at   timestamptz,
  last_touched_at    timestamptz,
  size_bytes         bigint,
  tier               evidence_tier,
  tier_rationale     text,
  signals            jsonb not null default '{}'::jsonb,  -- deterministic per-source facts
  raw_ref            jsonb not null default '{}'::jsonb,  -- pointer, never content
  stage              artifact_stage not null default 'enumerated',
  stage_reason       text,                   -- why it was dropped, for the UI
  content_hash       bytea,
  enumerated_at      timestamptz not null default now(),
  constraint artifact_index_unique unique (tenant_id, source_kind, source_id)
);
create index if not exists artifact_stage_idx
  on artifact_index (tenant_id, stage, last_touched_at desc);
create index if not exists artifact_source_idx
  on artifact_index (tenant_id, source_kind, stage);

-- --- ingestion runs + token accounting ---------------------------------------
do $$ begin
  create type run_state as enum (
    'queued','enumerating','filtering','triaging','extracting',
    'committing','done','failed','cancelled','budget_exceeded'
  );
exception when duplicate_object then null; end $$;

create table if not exists ingest_run (
  id             uuid primary key default gen_random_uuid(),
  tenant_id      uuid not null references profile(tenant_id) on delete cascade,
  source_kind    text not null references source_catalog(kind),
  state          run_state not null default 'queued',
  -- Enforced pre-flight, not discovered mid-run: a stage whose projected token
  -- cost would exceed the remaining budget refuses to start.
  token_budget   bigint not null default 2000000,
  tokens_spent   bigint not null default 0,
  input_hash     bytea,                     -- makes replay idempotent
  started_at     timestamptz not null default now(),
  finished_at    timestamptz,
  error          text,
  stats          jsonb not null default '{}'::jsonb
);
create index if not exists ingest_run_lookup
  on ingest_run (tenant_id, source_kind, started_at desc);

-- One row per funnel stage per run: the volume reduction and the token cost.
-- This is what makes "context management is perfect" a measurement rather than
-- an assertion — every stage reports what it saw, dropped, and spent.
create table if not exists ingest_stage_log (
  id              bigserial primary key,
  run_id          uuid not null references ingest_run(id) on delete cascade,
  stage           text not null,             -- 'enumerate'|'filter'|'triage'|'extract'
  items_in        int not null default 0,
  items_out       int not null default 0,
  model           text,                      -- null for the no-LLM stages
  input_tokens    bigint not null default 0,
  output_tokens   bigint not null default 0,
  cache_read_tokens bigint not null default 0,
  max_context_tokens int not null default 0,  -- largest single request in the stage
  duration_ms     int,
  at              timestamptz not null default now()
);
create index if not exists ingest_stage_log_run_idx on ingest_stage_log (run_id, at);

-- --- row-level security -------------------------------------------------------
-- Same caveat as 0001: advisory for the app's superuser connection, load-bearing
-- for browser-side roles. Explicit tenant filtering is the primary defence.
alter table profile           enable row level security;
alter table source_connection enable row level security;
alter table consent_event     enable row level security;
alter table artifact_index    enable row level security;
alter table ingest_run        enable row level security;

drop policy if exists profile_self on profile;
create policy profile_self on profile
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists source_connection_self on source_connection;
create policy source_connection_self on source_connection
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists consent_event_self on consent_event;
create policy consent_event_self on consent_event
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists artifact_index_self on artifact_index;
create policy artifact_index_self on artifact_index
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists ingest_run_self on ingest_run;
create policy ingest_run_self on ingest_run
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

-- source_catalog is global reference data: readable by all, writable by the
-- registry sync only (which runs as the app role).
alter table source_catalog enable row level security;
drop policy if exists source_catalog_read on source_catalog;
create policy source_catalog_read on source_catalog for select using (true);
