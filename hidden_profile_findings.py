"""手がかりの文・職種・候補者名(先行研究の公開コードから、そのまま持ってきたもの)

出典:https://github.com/skojaku/multi-agent-discussion-withholding(commit 5786c4a)
      workflow/scripts/harness/make_hidden_profile.py の FINDINGS_CORE・ROLES・NAMES
論文:Multi-agent discussion gains less when dissent is withheld(arXiv:2609.38324)

MIT License

Copyright (c) 2026 Sadamori Kojaku

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

FINDINGS_CORE = [
    'rewrote the payments API and cut p99 latency from 900 ms to 120 ms',
    'ran the migration off the legacy monolith with no customer-visible downtime',
    'is the maintainer of an open-source library with 12k stars',
    'cut the CI suite from 40 minutes to 6 without dropping coverage',
    'found and fixed a data-corruption bug that had survived two audits',
    'mentored three junior engineers who were all promoted within the year',
    'designed the sharding scheme that carried a 20x traffic increase',
    'wrote the incident review that changed how the whole org does on-call',
    'shipped the mobile checkout flow that lifted conversion by 4 points',
    'reduced cloud spend by 38% without a measurable latency regression',
    'led the SOC 2 remediation and closed every finding before the deadline',
    'built the feature-flag system now used by every team in the company',
    'took a stalled machine-learning project to production in one quarter',
    'rewrote the on-call runbooks, and page volume fell by half',
    'negotiated the API contract that unblocked the largest partner integration',
    'diagnosed a memory leak that three other engineers had failed to reproduce',
    'introduced property-based testing and it caught two production-class bugs',
    'kept a 99.99% availability target through a full datacentre failover',
    'wrote the internal design doc that is still the reference for new services',
    'shipped the search reranking change that cut zero-result queries by a third',
    'automated the release process, taking deploys from weekly to hourly',
    'handled the customer escalation that saved a renewal worth seven figures',
    'built the data pipeline that replaced four fragile cron jobs',
    "presented at an industry conference on the team's storage architecture",
    'rebuilt the permissions model after finding a privilege-escalation path',
    'cut the onboarding time for new engineers from three weeks to four days',
    'owned the GDPR data-deletion work end to end and passed the external audit',
    'wrote the load generator that exposed the capacity ceiling before launch',
    'refactored the billing logic that had accumulated nine years of exceptions',
    "shipped the offline mode that became the most-requested feature's answer",
    'led the postmortem culture change away from blame and towards mechanisms',
    'built the schema-migration tool the platform team now depends on',
    'took over an unowned service and brought its error budget back into the green',
    'improved model inference throughput 5x by rewriting the batching layer',
    'wrote the fuzzing harness that found the parser bug before an attacker did',
    'moved the analytics stack to columnar storage and queries got 30x faster',
    'designed the retry and backoff policy that ended a recurring thundering herd',
    'shipped accessibility fixes that took the product to WCAG 2.1 AA',
    'built the canary analysis that now blocks a third of bad deploys automatically',
    'documented the undocumented protocol that two teams had been guessing at',
    'ran the vendor evaluation that avoided a costly database migration',
    'wrote the caching layer that took read load off the primary by 70%',
    'turned an ad-hoc spreadsheet process into a service the finance team uses daily',
    'found the race condition behind a class of intermittent test failures',
    'led the API versioning strategy that let three clients upgrade independently',
    'reduced the alerting false-positive rate from 60% to under 10%',
    'shipped the localisation work that opened two new markets on schedule',
    'rebuilt the deployment pipeline so rollbacks take 90 seconds, not an hour',
    'wrote the query planner change that removed the nightly batch window',
    'took the flaky end-to-end suite from 12% failure to under 1%',
    'designed the event schema that unblocked the whole experimentation platform',
    'led the effort that cut mean time to recovery from 4 hours to 25 minutes',
    'built the internal CLI that half the engineering org now uses daily',
    'handled a security disclosure end to end, including the customer comms',
    'reworked the index strategy and dropped storage cost by a fifth',
    'shipped the streaming ingestion path that retired the old batch importer',
]

ROLES = [
    ('staff backend engineer', 'the payments platform team'),
    ('senior infrastructure engineer', 'the core platform team'),
    ('machine-learning engineer', 'the ranking team'),
    ('site reliability engineer', 'the availability team'),
    ('security engineer', 'the product security team'),
    ('data engineer', 'the analytics platform team'),
]

NAMES = [
    'Avery',
    'Blake',
    'Casey',
    'Devon',
    'Ellis',
    'Finley',
    'Harper',
    'Jordan',
    'Kendall',
    'Logan',
    'Morgan',
    'Parker',
    'Quinn',
    'Riley',
    'Sawyer',
    'Tatum',
]
