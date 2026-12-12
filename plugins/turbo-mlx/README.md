# Turbo MLX plugin for coding agents

An [Agent Skill](https://agentskills.io) that lets a coding agent make images, short videos with
sound, songs, sound effects, 3D objects and upscales on your Mac, with the `turbo` command line
that ships inside [Turbo MLX](https://github.com/rinste/turbo-mlx). The agent checks what your Mac
can run, asks before downloading a model, generates, and reports the file and its seed. Nothing
leaves the Mac.

You need Turbo MLX (from the [GitHub release](https://github.com/rinste/turbo-mlx/releases/latest))
on a Mac with Apple silicon. Put `turbo` on your PATH once (or let the agent call it by its path):

```bash
"/Applications/Turbo MLX.app/Contents/MacOS/turbo" link    # ~/.local/bin/turbo
```

## Install

**Claude Code**

```bash
claude plugin marketplace add rinste/turbo-mlx
claude plugin install turbo-mlx@turbo-mlx
```

or, in a session, `/plugin marketplace add rinste/turbo-mlx` then `/plugin install turbo-mlx@turbo-mlx`.

**OpenAI Codex**

```bash
codex plugin marketplace add rinste/turbo-mlx --sparse .agents --sparse plugins/turbo-mlx
codex plugin add turbo-mlx@turbo-mlx
```

**GitHub Copilot CLI**

```bash
copilot plugin marketplace add rinste/turbo-mlx
copilot plugin install turbo-mlx@turbo-mlx
```

**VS Code (Copilot agent plugins)**: add `"chat.plugins.marketplaces": ["rinste/turbo-mlx"]` to
your settings, then install *turbo-mlx* from *Chat: Open Customizations*.

**Antigravity**

```bash
git clone --depth 1 https://github.com/rinste/turbo-mlx
agy plugin install ./turbo-mlx/plugins/turbo-mlx
```

**Gemini CLI**

```bash
gemini skills install https://github.com/rinste/turbo-mlx.git --path plugins/turbo-mlx/skills/turbo-mlx
```

**Cursor**: team admins import `https://github.com/rinste/turbo-mlx` as a team marketplace
(Dashboard → Plugins & MCPs); for yourself, copy `plugins/turbo-mlx` to `~/.cursor/plugins/local/turbo-mlx`.

**Any other agent** (Windsurf, OpenCode, Amp…), with [skills](https://github.com/vercel-labs/skills):

```bash
npx skills add rinste/turbo-mlx --skill turbo-mlx
```

## What's inside

```
plugins/turbo-mlx/
├── plugin.json                    Agent Plugins 1.0 manifest (Copilot, VS Code, Codex, Cursor)
├── .claude-plugin/plugin.json     Claude Code
├── .cursor-plugin/plugin.json     Cursor
├── .antigravity-plugin/plugin.json  Antigravity
└── skills/turbo-mlx/
    ├── SKILL.md                   how to find, check, generate, download, recover
    ├── references/models.md       the catalog: what each model is good at
    ├── references/troubleshooting.md
    └── agents/openai.yaml         Codex's display name
```

The marketplaces that list it are at the repository's root: `.claude-plugin/marketplace.json`
(Claude Code, and read by Codex, Copilot and `npx skills` too), `.github/plugin/marketplace.json`
(Copilot), `.cursor-plugin/marketplace.json` (Cursor) and `.agents/plugins/marketplace.json` (Codex).

The skill's examples are tested: `Engine/Tests/TurboCLIKitTests/SkillTests.swift` runs every
`turbo …` line of the skill through the tool's own parser and catalog, so the skill cannot teach a
flag or a model the tool does not have. `PluginManifestTests.swift` keeps the manifests in step
(name, version — the tool's — and description).
