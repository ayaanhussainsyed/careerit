-- =============================================================================
-- 0008_modes — the Inference tab stops being one thing.
--
-- Until now every question took the same path: rewrite, hybrid search over the
-- person's own graph, adjudicate, write, check. That path is correct for the
-- question the tab was built for — "what can I actually prove?" — and wrong for
-- the three questions people ask immediately afterwards, which are "what does
-- the market want?", "what is between me and that job?" and "turn this into a
-- résumé". Those need a different corpus, a different traversal and a different
-- output shape, and answering them out of the graph-only pipeline produces
-- confident prose about the wrong data.
--
-- So a thread now carries a MODE. Two columns and a table:
--
--   inference_thread.mode    what the person picked. 'auto' means they did not
--                            pick, and the router decides per question.
--   inference_message.mode   what actually ran. Distinct from the thread's
--                            setting on purpose: under 'auto' the answer to
--                            "what am I credited with" and the answer to "what
--                            pays best in my field" came out of different
--                            machinery, and a thread that records only 'auto'
--                            cannot tell you which. Auditing an answer means
--                            knowing which pipeline produced it.
--
-- Nullable and defaulted so existing rows keep working: every thread written
-- before this migration was Skill Inference, and 'auto' resolving to skill
-- inference for a graph question is the same behaviour it already had.
-- =============================================================================

alter table inference_thread
  add column if not exists mode text not null default 'auto';
alter table inference_message
  add column if not exists mode text;

comment on column inference_thread.mode is
  'What the person selected: auto | skill | market | gap | resume. '
  '''auto'' routes per question — see packages.inference.modes.';
comment on column inference_message.mode is
  'The mode that actually ran for this message. Under ''auto'' this is the '
  'router''s decision, and it is the only record of which pipeline wrote it.';

-- The rail groups by mode, and a thread list is ordered by recency, so the
-- index carries both.
create index if not exists inference_thread_mode_idx
  on inference_thread (tenant_id, mode, updated_at desc);

-- --- attachments --------------------------------------------------------------
-- A document handed to the chat is NOT evidence, and the schema says so by
-- keeping it in its own table rather than in `evidence`.
--
-- This is the distinction the whole product rests on. Evidence is something a
-- source produced — a commit, a document with a revision history, a colleague's
-- recommendation — and it is tiered by how independently checkable it is. A PDF
-- dropped into a chat box is a person handing us a file mid-sentence: it is
-- perfectly good *context* for the turn ("here is the job description, compare
-- me against it") and it is not a claim about them that anyone could check.
-- Writing it into the graph would launder a paste into a credential, which is
-- the exact failure `packages.ingest` is arranged to prevent.
--
-- The route into the graph stays where it was: Sources → upload, which runs
-- triage, extraction, tiering and adjudication. This table is the other thing —
-- turn-scoped context, stored so a thread can be replayed and so "what was it
-- reading when it said that" stays answerable.
--
-- The extracted TEXT is stored and the bytes are not. Once text is out of a PDF
-- the bytes answer no question this system asks, and storing a person's uploaded
-- files is a liability that buys nothing.
create table if not exists inference_attachment (
  id         uuid primary key default gen_random_uuid(),
  tenant_id  uuid not null references profile(tenant_id) on delete cascade,
  -- Both nullable: a file is uploaded from the composer BEFORE the question is
  -- sent, so at insert time there is no thread yet and no message yet. They are
  -- bound when the turn that used the file is written.
  thread_id  uuid references inference_thread(id) on delete cascade,
  message_id uuid references inference_message(id) on delete set null,
  filename   text not null,
  mime_type  text not null default 'text/plain',
  bytes      integer not null default 0,
  chars      integer not null default 0,
  body       text not null default '',
  -- Page counts, revision counts, detected document kind — whatever the reader
  -- could measure. Same shape as `artifact.signals`, deliberately: if one of
  -- these is later promoted into the graph it should not need reshaping.
  meta       jsonb not null default '{}'::jsonb,
  at         timestamptz not null default now()
);

create index if not exists inference_attachment_tenant_idx
  on inference_attachment (tenant_id, at desc);
create index if not exists inference_attachment_thread_idx
  on inference_attachment (thread_id, at);
-- Unbound uploads — the file picked and then abandoned without sending. Swept
-- on a schedule; the index is what makes the sweep cheap.
create index if not exists inference_attachment_orphan_idx
  on inference_attachment (at) where thread_id is null;

-- --- row-level security -------------------------------------------------------
-- Same standing as 0001_core and 0007: advisory today because the app connects
-- as a superuser through the pooler, load-bearing the moment it stops. The
-- actual isolation boundary is the explicit tenant predicate in every statement
-- in packages/inference/store.py and packages/inference/attachments.py.
alter table inference_attachment enable row level security;

drop policy if exists inference_attachment_tenant_isolation on inference_attachment;
create policy inference_attachment_tenant_isolation on inference_attachment
  using (tenant_id = auth.uid()) with check (tenant_id = auth.uid());
