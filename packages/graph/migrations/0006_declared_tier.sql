-- =============================================================================
-- 0006_declared_tier — persist a connector's per-artifact tier ceiling.
--
-- Found by running a LinkedIn export end to end. The connector correctly
-- declares `Positions.csv` as Tier D (you typed it) and
-- `Recommendations_Received.csv` as Tier B (a colleague wrote it). But tiering
-- happens in stage 2, on artifacts REHYDRATED from `artifact_index` — and the
-- declaration was not stored, so it was gone by then. `classify_tier` fell back
-- to the source's ceiling, which for a LinkedIn export is B.
--
-- The result was every self-typed job title being classified as third-party
-- attested and becoming citable. That is precisely the failure this system
-- exists to prevent, arriving through the back door of a round trip.
--
-- Storing the declaration makes the tier reproducible wherever it is computed,
-- which is what it should have been from the start.
-- =============================================================================

alter table artifact_index
  add column if not exists declared_tier evidence_tier;
alter table artifact_index
  add column if not exists declared_reason text;

comment on column artifact_index.declared_tier is
  'Connector-declared ceiling for THIS artifact. Only ever weakens the source''s '
  'ceiling — see packages.ingest.artifact.classify_tier.';
