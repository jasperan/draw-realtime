<goal>
Improve draw-realtime through an autonomous quality loop that makes the project easier to validate, safer to operate, and simpler to maintain without changing model output behavior or frontend product scope.
</goal>

<constraints>
- Do not force breaking dependency upgrades without first documenting impact and proving the app still builds.
- Do not hide security findings by suppressing tools or weakening checks.
- For security-sensitive changes, add or update a focused regression test before editing production code when feasible.
</constraints>

<done_when>
- One improvement is implemented in tracked files, tied to one lane: reproducible validation, test coverage, security hardening, dependency posture, documentation accuracy, or dead-code/duplication cleanup.
- `./scripts/verify.sh` has been run and its pass/fail/skip summary reported; a check that cannot run is reported with its exact command, error and the assumption needed to unblock it.
- The final diff had a code review pass and a security review pass (secrets scan, dependency and static checks); accepted findings are fixed, rejected ones explained.
</done_when>

<output_contract>
One-line outcome; verification commands and results; code and security review status; remaining risks or blocked checks; recommended next /goal prompt.
</output_contract>
