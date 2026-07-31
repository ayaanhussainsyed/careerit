-- =============================================================================
-- 0004_edge_live_unique — make edge writes idempotent.
--
-- 0001 declared `unique (tenant_id, src, dst, rel, valid_from)`. Because
-- valid_from defaults to now(), every re-insert produced a distinct key and
-- `on conflict do nothing` never fired — so re-ingesting an unchanged repo
-- duplicated every edge. Nodes were idempotent (they key off content_hash);
-- edges silently were not.
--
-- The correct invariant is temporal: at most ONE LIVE edge of a given type
-- between two nodes, with any number of retired ones behind it. A partial unique
-- index expresses exactly that.
-- =============================================================================

alter table edge drop constraint if exists edge_unique;

-- Deduplicate any live edges the old constraint let through, keeping the oldest.
with ranked as (
  select id,
         row_number() over (
           partition by tenant_id, src, dst, rel
           order by valid_from, id
         ) as rn
  from edge
  where valid_to is null
)
update edge e
set valid_to = now()
from ranked r
where e.id = r.id and r.rn > 1;

create unique index if not exists edge_live_unique
  on edge (tenant_id, src, dst, rel)
  where valid_to is null;
