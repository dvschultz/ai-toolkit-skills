@AGENTS.md

## Claude Code notes

- Skills load from `.claude/skills/`, which holds symlinks into `skills/`. Edit `skills/<name>/`, never the link. A newly added link is picked up at the next Claude Code start.
- Invoke a skill with `/<name>` or the Skill tool. In skill text, other skills are named in plain prose so the same files work in Codex and Hermes; resolve those names to the Skill tool.
- Don't use `${CLAUDE_SKILL_DIR}` in skill files. Codex and Hermes leave it literal; write paths relative to the skill folder instead.
