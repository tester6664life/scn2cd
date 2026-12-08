#!/usr/bin/env bash

CMD=$(jq -r '.tool_input.command // ""')

if printf '%s' "$CMD" | grep -Eq 'git[[:space:]]+push.*\bmain\b|:main\b|rm[[:space:]]+-rf[[:space:]]+(/|~)([[:space:]]|$)'; then
  printf '%s\n' '{"decision": "deny", "reason": "Blocked by hook: direct push to main or destructive rm is forbidden. Use a feature branch and PR."}'
  exit 2
fi

printf '%s\n' '{"decision": "allow"}'
exit 0
