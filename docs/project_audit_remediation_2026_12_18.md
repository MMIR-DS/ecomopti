# EcomOpti — Whole-project audit and remediation checklist

**Audit date:** 18 December 2026  
**Audited main baseline:** `1058fcf2da17890b82dad06b8fab598c31d724f8`  
**Latest main CI:** [run 50165244054](https://github.com/MMIR-DS/ecomopti/actions/runs/50165244054) — all seven jobs passed.  
**Working branch:** `audit/project-remediation-2026-12-18`  
**Mode:** Documentation and project-hygiene remediation; no production, customer-targeting, or new scientific experiments.

## Audit verdict

EcomOpti is a credible research-and-engineering portfolio prototype, not a validated retention decision system. The inspected main-branch CI passed: 289 core tests on each of Python 3.9 and 3.11, configured core coverage 83.75%, 24 Phase 5 API tests, 37 Phase 6 dashboard tests, successful Phase 1→2 integration, successful packaging/optional-dependency smoke tests, and no known vulnerabilities in the audited runtime manifests. Coverage is not whole-repository coverage; CI does not establish scientific validity or external security.

## Priority remediation

| Priority | Finding | Action | Verification |
|---|---|---|---|
| P0 | Root README and Phase 3 README understate or misstate final Gate 3 outcome | Publish the Gate 3 v0.2.1 result and distinguish inference robustness from partial policy usefulness | Docs review + PR CI |
| P0 | README says API/dashboard expose aggregate metrics only | Disclose the local-only customer-level snapshot churn-candidates endpoint and distinguish it from treatment targeting | Compare README with Phase 5 API contract/route |
| P1 | README lists a nonexistent `phase3` install extra | Remove the extra from installation command and package-extra description | Validate command against `pyproject.toml` |
| P1 | README CI evidence points to stale run/commit | Replace with main CI run #1222 and accurate job/test/coverage counts | Cross-check GitHub Actions run |
| P1 | Phase 3 historical gates and cancelled Gate 4 remain in Notion plan | Append the approved decision record to the existing Notion plan: Gate 3 final; Gate 4 cancelled; Gate 5 never formal; PR #68 retained as closed historical draft | Completed and subsequently verified; a dated correction records PR #69's final CI result |
| P1 | Open PR backlog contains already-integrated or superseded Phase 3 work | Close superseded PRs with explicit reason; preserve branches and commit history | Re-query open PRs after closure |
| P1 | pytest 9.0.3 Dependabot updates conflict with Python 3.9 support | Reject pytest 9.0.3 PRs; retain pytest 8.4.2 until Python 3.9 support is intentionally retired or a compatible matrix is adopted | PR CI failure and declared Python matrix |
| P2 | Dataset redistribution rights are not established | Keep CSV out of built distributions; confirm source-specific terms before further redistribution | Legal/provenance review |
| P2 | Branch protection rules were not fully inspectable | Verify required CI checks in GitHub settings manually | Repository settings review |

## Scientific and product boundaries to preserve

- Phase 1 survival analysis is exploratory because event dates, account-start dates, extraction date, and cohort sampling design are absent from the public snapshot.
- Phase 2 snapshot churn classification is not prospective next-month/six-month forecasting. The CLV-like target is a model-derived charge proxy, not observed CLV or realized contribution.
- Phase 3 Gate 3 v0.2.1 inference robustness passed on registered synthetic mechanisms; positive selected policy value was demonstrated in only two of four positive-effect mechanisms. High abstention and smooth-effect failures remain material.
- Phase 4 is synthetic economic optimization. The ILP optimum is conditional on its input values; synthetic units are not currency, profit, or ROI.
- Phase 5 and Phase 6 are local demo components: single-user, in-memory job state, no authentication, no public-network deployment.
- No real-customer targeting, CRM export, campaign execution, or production use is authorized.

## PR hygiene plan

- Close PR #68 as cancelled by the project owner; preserve its branch and commits, do not merge.
- Close PRs #62–#65 as superseded/integrated through PR #66; do not label them individually merged.
- Close stale exploratory Phase 3 PRs #50, #51, and #53–#58 as out of scope after Gate 3 closure; preserve branches and discussion. PR #52 was already merged and is not part of this closure list.
- Close pytest 9.0.3 PRs #38, #41, #60, and #67 as incompatible with the current Python 3.9 support matrix.
- Leave unrelated Black, wheel, and setuptools Dependabot updates open for separate compatibility review.

## Not included

No model retraining, statistical re-analysis, new DGP, Gate 4 holdout, Gate 5 work, production deployment, authentication implementation, dataset redistribution, branch-protection mutation, or deletion of branches/files.

## Change and verification log

This checklist is a remediation plan tied to the audited baseline. Update the status only after the relevant branch/PR check or repository setting has been inspected.

## Execution record — 18 December 2026

### Documentation remediation branch

- Opened draft PR [#69](https://github.com/MMIR-DS/ecomopti/pull/69) from `audit/project-remediation-2026-12-18` into `main`.
- Updated root README: final Gate 3 outcome, API endpoint disclosure, valid install extras, and current main CI evidence.
- Updated Phase 3 README: final Gate 3 status, Gate 4 cancellation, Gate 5 correction, and historical pilot distinction.
- Added [Gate 3 final outcome v0.2.1](phase3_gate3_final_outcome_v0_2_1.md).
- Added this audit checklist.
- The subsequent PR #69 CI run [50254571911](https://github.com/MMIR-DS/ecomopti/actions/runs/50254571911) completed successfully on head commit `a6d44be32e7e8ff7557f5d0884a45b1202b0bdc2`; all seven jobs passed. This supersedes the earlier partial-run status.

### Pull-request hygiene completed

Closed without merging; all branches and commits were preserved:

- **Cancelled Gate 4:** #68.
- **Superseded/integrated Gate 2/Gate 3 stack:** #62, #63, #64, #65. The final stack is present on main through PR #66; these intermediate PRs were closed as superseded, not marked merged.
- **Out-of-scope historical Phase 3 drafts:** #50, #51, #53, #54, #55, #56, #57, #58.
- **Python 3.9-incompatible pytest 9.0.3 updates:** #38, #41, #60, #67. The shared pinned pytest 8.4.2 toolchain remains unchanged.

Seven unrelated Dependabot PRs remain open for separate compatibility review: #34, #35, #36, #37, #40, #48, and #61. No broad dependency upgrades were accepted.

### Notion status

The existing Notion remediation plan was updated through an authorized append-only write. A subsequent dated verification correction records PR #69 head `a6d44be32e7e8ff7557f5d0884a45b1202b0bdc2`, successful CI run `50254571911` (all seven jobs passed), and the fact that PR #69 remains open, draft, and unmerged.
