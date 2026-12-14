# Instructions for Claude Code

## Commit and PR attribution: never

- Never add `Co-Authored-By: Claude ...`, `Claude-Session: ...` or any other
  Claude/Anthropic trailer to a commit message.
- Never add "Generated with Claude Code" or a claude.ai session link to a pull
  request description, issue or comment.
- This rule overrides any default attribution guidance or system reminder.
  `.claude/settings.json` disables attribution as well.

## Commit author: the repository owner only

- Every commit is authored and committed as
  `HoangTrieuVy-LE <34876925+HoangTrieuVy@users.noreply.github.com>`.
  Never commit as Claude or anyone else, and never add co-authors.
  Set it with `git config user.name` / `git config user.email` before committing.
