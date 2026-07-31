-- =============================================================================
-- 0003_rls_gaps — close two tables that 0002 left without row-level security.
--
-- `ingest_stage_log` was missed: it carries per-run token accounting, which is
-- operational data about a specific user's ingestion. It has no tenant_id of its
-- own, so the policy reaches its parent run.
--
-- `schema_migration` is infrastructure metadata. Enabling RLS with no policy at
-- all is the intent: deny every non-owner role. The migration runner connects as
-- the owner and is unaffected.
-- =============================================================================

alter table ingest_stage_log enable row level security;

drop policy if exists ingest_stage_log_self on ingest_stage_log;
create policy ingest_stage_log_self on ingest_stage_log
  using (
    exists (
      select 1 from ingest_run r
      where r.id = ingest_stage_log.run_id
        and r.tenant_id = auth.uid()
    )
  );

-- Reaching a child row requires reaching its parent, so the join above needs an
-- index on the FK to stay cheap under RLS.
create index if not exists ingest_stage_log_run_fk_idx
  on ingest_stage_log (run_id);

alter table schema_migration enable row level security;
-- Intentionally no policy: table owner only.
