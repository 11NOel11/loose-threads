# Copilot instructions for loose-threads

How the repo works is in [`AGENTS.md`](../AGENTS.md) at the repo root; read it first.

When asked to review a pull request, check that:
- the change matches the linked issue's "Done when" list;
- new behaviour has a test that would fail without the change;
- nothing pretrained is used (course rule): every learnable parameter is trained from scratch;
- anything fitted to data uses the training split only;
- no personal paths, hostnames, IP addresses, emails, tokens or data files are added;
- docs are updated when behaviour changes.
Keep comments short and specific.
