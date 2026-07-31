-- =============================================================================
-- 0005_ingest_e2e — what an actually-running pipeline needs that the design did
-- not anticipate.
--
-- 0002 described the funnel. Running it surfaced four gaps:
--
--   1. Extraction needs a body. For GitHub we re-read the source; for an upload
--      or a pasted note there IS no source to re-read, so the text has to live
--      somewhere. `artifact_body` is that somewhere, deliberately separate from
--      `artifact_index` so the metadata table stays cheap to scan and the one
--      table holding user content is obvious to anyone auditing this schema.
--   2. Drop reasons were computed and then thrown away. "800 of 10,000 files
--      survived" is useless without "and 6,200 were never edited by you".
--   3. Whether a model was involved in a run was unknowable after the fact.
--   4. Nothing linked a graph node back to the artifact row it came from, so
--      the profile page could not show provenance without guessing at keys.
-- =============================================================================

-- --- 1. bodies ----------------------------------------------------------------
-- The ONLY table in this schema that holds user content rather than metadata
-- about it. Everything else stores pointers. Kept separate so that is visible.
create table if not exists artifact_body (
  artifact_id uuid primary key references artifact_index(id) on delete cascade,
  tenant_id   uuid not null references profile(tenant_id) on delete cascade,
  body        text not null,
  byte_len    int  not null default 0,
  -- True when the upload exceeded the store cap. Recorded rather than hidden:
  -- an artifact that got cut is a fact about the run.
  truncated   boolean not null default false,
  stored_at   timestamptz not null default now()
);
create index if not exists artifact_body_tenant_idx on artifact_body (tenant_id);

alter table artifact_body enable row level security;
drop policy if exists artifact_body_self on artifact_body;
create policy artifact_body_self on artifact_body
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

-- --- 2. drop accounting -------------------------------------------------------
-- Per-reason counts, e.g. {"not_authored": 6200, "trivial_edit": 1100}. This is
-- what turns the funnel from a claim into a measurement the user can read.
alter table ingest_stage_log
  add column if not exists drops jsonb not null default '{}'::jsonb;

-- --- 3. was a model involved? -------------------------------------------------
-- 'deterministic' — no model touched this run at all. Rules only.
-- 'model'         — triage and/or extraction called an LLM.
-- Queryable rather than buried in `stats`, because "which of my evidence came
-- from a model" is a question a user is entitled to ask.
alter table ingest_run
  add column if not exists mode text not null default 'deterministic';
alter table ingest_run
  drop constraint if exists ingest_run_mode_check;
alter table ingest_run
  add constraint ingest_run_mode_check check (mode in ('deterministic', 'model'));

-- --- 4. artifact <-> graph linkage --------------------------------------------
-- `node_key` is the canonical key of this artifact's node in the graph. Storing
-- it means provenance is a join rather than a key-format convention that two
-- modules have to agree on forever.
alter table artifact_index
  add column if not exists node_key text;
alter table artifact_index
  add column if not exists evidence_count int not null default 0;
alter table artifact_index
  add column if not exists last_run_id uuid references ingest_run(id) on delete set null;
alter table artifact_index
  add column if not exists triage_score real;
alter table artifact_index
  add column if not exists updated_at timestamptz not null default now();

create index if not exists artifact_run_idx on artifact_index (last_run_id, stage);
create index if not exists artifact_node_key_idx on artifact_index (tenant_id, node_key);

-- --- 5. onboarding ------------------------------------------------------------
-- Distinct from `created_at`: a profile row can exist (created by a connector
-- FK requirement) before the person has actually told us who they are.
alter table profile
  add column if not exists onboarded_at timestamptz;
