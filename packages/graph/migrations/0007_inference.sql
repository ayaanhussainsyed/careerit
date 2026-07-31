-- =============================================================================
-- 0007_inference — what the Skill Inference tab needs that the graph did not
-- already provide: a lexical index that covers every node kind, and somewhere
-- to keep a conversation.
--
-- The lexical half of hybrid search was, until now, indexed on `props->>'text'`
-- alone (0001_core). That was written when skills were the only searchable
-- thing, and skills are the only kind that carries a `text` prop. Evidence
-- carries `claim`; artifacts carry `title`. So the one node kind a person
-- actually asks about — their own evidence — was reachable by the vector
-- channel and by nothing else, and a query naming an exact phrase from their
-- own writing lost to a fuzzy neighbour. A hybrid search whose lexical arm
-- cannot see two thirds of the corpus is a vector search wearing a hat.
--
-- The fix is one immutable function, indexed. Putting it in a function rather
-- than inlining the expression matters: an index on an expression is only used
-- when the query repeats that expression *character for character*, and an
-- expression duplicated between a migration and a Python string literal will
-- eventually drift. `node_searchable(props)` cannot drift from itself.
-- =============================================================================

-- --- searchable projection ----------------------------------------------------
-- Every prop that is prose about the node, concatenated. Aliases are included
-- as their raw JSON rendering ('["k8s","kube"]') because the tokeniser throws
-- the punctuation away and keeps the words, which is the whole requirement —
-- and unnesting a jsonb array is not immutable, so it could not be indexed.
create or replace function node_searchable(p jsonb) returns text
language sql immutable parallel safe as $$
  select btrim(
    coalesce(p->>'text',    '') || ' ' ||
    coalesce(p->>'label',   '') || ' ' ||
    coalesce(p->>'title',   '') || ' ' ||
    coalesce(p->>'claim',   '') || ' ' ||
    coalesce(p->>'aliases', '') || ' ' ||
    coalesce(p->>'domain',  '') || ' ' ||
    coalesce(p->>'cluster', '')
  )
$$;

create index if not exists node_search_fts_idx on node
  using gin (to_tsvector('english', node_searchable(props)));

create index if not exists node_search_trgm_idx on node
  using gin (node_searchable(props) gin_trgm_ops);

-- Time travel ("what did my profile look like in March") reads the bitemporal
-- history rather than the live rows, so it cannot use any of the partial
-- indexes that say `where valid_to is null`. This is the index for that path.
create index if not exists node_history_idx on node (tenant_id, kind, valid_from, valid_to);
create index if not exists edge_history_idx on edge (tenant_id, rel, valid_from, valid_to);

-- --- conversation -------------------------------------------------------------
-- A thread is kept server-side rather than in the browser for one reason that
-- is not convenience: the answers cite evidence keys, and a citation is only
-- checkable while the thing it points at is still resolvable. Keeping the
-- exchange next to the graph it was derived from means "why did it say that in
-- April" stays answerable in June.
create table if not exists inference_thread (
  id         uuid primary key default gen_random_uuid(),
  tenant_id  uuid not null references profile(tenant_id) on delete cascade,
  title      text not null default 'New thread',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists inference_thread_tenant_idx
  on inference_thread (tenant_id, updated_at desc);

create table if not exists inference_message (
  id        uuid primary key default gen_random_uuid(),
  thread_id uuid not null references inference_thread(id) on delete cascade,
  tenant_id uuid not null,
  role      text not null check (role in ('user', 'assistant')),
  body      text not null,
  -- Everything the engine did to produce this: the rewritten queries, which
  -- channel found each hit, the rerank scores, the quality verdict and any
  -- repair pass. Stored because an answer nobody can audit is exactly the thing
  -- this product exists to replace.
  trace     jsonb not null default '{}'::jsonb,
  -- The derivation, binarised, as rendered beside the answer.
  tree      jsonb,
  -- 'answered' | 'insufficient' | 'refused' — an answer that declined to credit
  -- something is a different outcome from one that had nothing to say, and
  -- collapsing them would hide the refusal that makes the credit trustworthy.
  verdict   text,
  at        timestamptz not null default now()
);
create index if not exists inference_message_thread_idx on inference_message (thread_id, at);
create index if not exists inference_message_tenant_idx on inference_message (tenant_id, at desc);

-- --- row-level security -------------------------------------------------------
-- Same standing as 0001_core: advisory today because the app connects as a
-- superuser through the pooler, load-bearing the moment it stops. Primary
-- defence remains explicit tenant filtering in every query in
-- packages/inference/store.py.
alter table inference_thread  enable row level security;
alter table inference_message enable row level security;

drop policy if exists inference_thread_tenant_isolation on inference_thread;
create policy inference_thread_tenant_isolation on inference_thread
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());

drop policy if exists inference_message_tenant_isolation on inference_message;
create policy inference_message_tenant_isolation on inference_message
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());
