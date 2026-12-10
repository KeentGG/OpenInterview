-- 0007_resume_count.sql — resuming an ended live interview.
-- Each resumed leg joins a fresh LiveKit room <session_id>-r<resume_count>
-- (LiveKit dispatches the agent once per room), so the count lives on the row.
alter table public.sessions
  add column if not exists resume_count integer not null default 0;
