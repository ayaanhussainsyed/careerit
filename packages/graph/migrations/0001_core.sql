-- =============================================================================
-- 0001_core — the knowledge graph substrate.
--
-- Supabase has no Apache AGE (verified against this instance: `age` is absent
-- from pg_available_extensions), so there is no Cypher engine. The graph is two
-- typed tables and traversal is recursive CTEs over them, with closures
-- materialised. The upside is that graph edges, embeddings, lexical indexes,
-- app rows and the job queue all share one transaction boundary, so a profile
-- write and its embedding cannot drift apart.
-- =============================================================================

create extension if not exists vector;      -- 0.8.2 here: halfvec + HNSW
create extension if not exists pg_trgm;     -- lexical channel
-- pgcrypto is already installed on Supabase; gen_random_uuid() comes from it.

-- --- node kinds ---------------------------------------------------------------
-- `artifact` is a thing that exists in the world (a repo, a doc, a published
-- article). `evidence` is an atomic, checkable claim derived FROM an artifact.
-- Keeping them separate is what lets one document support several claims and
-- lets a claim cite its exact locus inside the document.
do $$ begin
  create type node_kind as enum (
    'person','profile','project','artifact','evidence',
    'skill','skill_cluster','competency','concept',
    'role','role_archetype','company','requirement',
    'gap','spec','build','verification','resume_snapshot','market_signal',
    'institution','course','credential'
  );
exception when duplicate_object then null; end $$;

do $$ begin
  create type rel_type as enum (
    'evidences',        -- evidence -> skill/competency
    'demonstrates',     -- activity/evidence -> competency (non-technical spine)
    'extracted_from',   -- evidence -> artifact
    'implies',          -- skill -> skill (transitive; hand-reviewed only)
    'prereq_of',        -- skill -> skill
    'member_of',        -- skill -> skill_cluster
    'requires',         -- role/archetype -> skill
    'instance_of',      -- role -> archetype
    'posted_by',        -- role -> company
    'targets',          -- profile -> archetype
    'has_gap','gap_on','closes','attempts','produced','graded_by',
    'cites',            -- resume_snapshot -> evidence (the audit trail)
    'observed_in',      -- market_signal -> skill
    'authored',         -- person -> artifact
    'attests',          -- artifact (third-party) -> evidence
    'enrolled_in',      -- profile -> institution/course
    'earned'            -- profile -> credential
  );
exception when duplicate_object then null; end $$;

-- Who produced the artifact behind a claim. This is the whole anti-fabrication
-- model: 'a' is independently resolvable, 'b' was written by someone else about
-- you, 'c' is self-authored but corroborated by platform metadata you cannot
-- forge, 'd' is you typing. Only a/b/c may ever reach a resume.
do $$ begin
  create type evidence_tier as enum ('a','b','c','d');
exception when duplicate_object then null; end $$;

-- How deeply a skill is held. The difference between importing a library and
-- implementing the algorithm, or attending a project and leading it.
do $$ begin
  create type skill_depth as enum ('exposed','used','built','designed','taught');
exception when duplicate_object then null; end $$;

-- --- node --------------------------------------------------------------------
create table if not exists node (
  id            uuid primary key default gen_random_uuid(),
  tenant_id     uuid not null,
  kind          node_kind not null,
  key           text not null,               -- canonical natural key, e.g. 'skill:kubernetes'
  props         jsonb not null default '{}'::jsonb,
  embedding     halfvec(1024),               -- voyage-3-large / voyage-code-3
  tier          evidence_tier,               -- set on evidence nodes
  confidence    real not null default 1.0 check (confidence >= 0 and confidence <= 1),
  provenance    jsonb not null,              -- {source, extractor_ver, model, prompt_hash, request_id, at}
  content_hash  bytea not null,              -- idempotent re-ingestion
  valid_from    timestamptz not null default now(),
  valid_to      timestamptz,                 -- null = current row
  constraint node_key_unique unique (tenant_id, kind, key, valid_from),
  constraint node_tier_only_on_evidence
    check (tier is null or kind = 'evidence')
);

-- --- edge --------------------------------------------------------------------
create table if not exists edge (
  id          uuid primary key default gen_random_uuid(),
  tenant_id   uuid not null,
  src         uuid not null references node(id) on delete cascade,
  dst         uuid not null references node(id) on delete cascade,
  rel         rel_type not null,
  weight      real not null default 1.0 check (weight >= 0 and weight <= 1),
  props       jsonb not null default '{}'::jsonb,
  provenance  jsonb not null,
  valid_from  timestamptz not null default now(),
  valid_to    timestamptz,
  constraint edge_unique unique (tenant_id, src, dst, rel, valid_from),
  constraint edge_no_self_loop check (src <> dst)
);

-- --- indexes ------------------------------------------------------------------
-- Partial on `valid_to is null` because ~every read is "as of now"; the
-- bitemporal history is queried rarely and can afford a scan.
create index if not exists node_current_idx    on node (tenant_id, kind) where valid_to is null;
create index if not exists node_key_idx        on node (tenant_id, key)  where valid_to is null;
create index if not exists node_asof_idx       on node (tenant_id, valid_from, valid_to);
create index if not exists node_hash_idx       on node (tenant_id, content_hash);

create index if not exists node_embedding_idx  on node
  using hnsw (embedding halfvec_cosine_ops) with (m = 16, ef_construction = 64);

create index if not exists node_trgm_idx       on node
  using gin ((props->>'text') gin_trgm_ops);
create index if not exists node_fts_idx        on node
  using gin (to_tsvector('english', coalesce(props->>'text', '')));

create index if not exists edge_out_idx on edge (tenant_id, src, rel) where valid_to is null;
create index if not exists edge_in_idx  on edge (tenant_id, dst, rel) where valid_to is null;

-- --- audit --------------------------------------------------------------------
-- Every mutation passes through commit_delta(); this is the record of what it
-- did, so "why does my profile say this?" is answerable.
create table if not exists graph_audit (
  id           bigserial primary key,
  tenant_id    uuid not null,
  at           timestamptz not null default now(),
  actor        text not null,               -- 'ingest:github', 'cli', 'verifier', ...
  delta_hash   bytea not null,
  nodes_added  int not null default 0,
  edges_added  int not null default 0,
  nodes_closed int not null default 0,      -- valid_to set
  edges_closed int not null default 0,
  request_id   text,
  notes        jsonb not null default '{}'::jsonb
);
create index if not exists graph_audit_tenant_idx on graph_audit (tenant_id, at desc);

-- --- row-level security -------------------------------------------------------
-- IMPORTANT, and easy to get wrong: these policies do NOT protect the
-- application's own connection. The app connects through the session pooler as
-- `postgres`, a superuser, which bypasses RLS entirely. So:
--
--   * Primary defence is explicit tenant_id filtering in packages/graph/writer.py
--     and every query. There is a test that runs each query as two tenants.
--   * These policies are defence-in-depth for the `anon` / `authenticated`
--     roles that a browser-side Supabase client would use.
--   * Hardening step (Wave 11): give the app a dedicated non-superuser role so
--     RLS becomes load-bearing rather than advisory.
alter table node        enable row level security;
alter table edge        enable row level security;
alter table graph_audit enable row level security;

drop policy if exists node_tenant_isolation on node;
create policy node_tenant_isolation on node
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists edge_tenant_isolation on edge;
create policy edge_tenant_isolation on edge
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists graph_audit_tenant_isolation on graph_audit;
create policy graph_audit_tenant_isolation on graph_audit
  using (tenant_id = auth.uid());
