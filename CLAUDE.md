# GraphRL_StoryLevel

## Agent skills

### Issue tracker

Issues live as GitHub issues in `JackLi0711/GraphRL-StoryLevel`, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles, each label string equal to its role name. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Workflow

### Review before commit

After finishing each ticket and before committing it, run `/mattpocock-skills:code-review` on the ticket's changes, covering both axes: Standards (this repo's coding standards) and Spec (the ticket's issue and its parent spec). Fix the findings or record why one is not fixed, then commit.
