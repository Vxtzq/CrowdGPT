#!/usr/bin/env python3
"""The changelog: notes for the next version in changes/next/, released versions in CHANGELOG.md,
and the changelog page of the site, generated from both.

    python scripts/changelog.py check                          # notes and CHANGELOG.md are well formed
    python scripts/changelog.py needs-note --base A --head B   # a change to the client brings a note
    python scripts/changelog.py release 4.32 2026-12-18        # move the notes into CHANGELOG.md
    python scripts/changelog.py render                         # rewrite the changelog pages and feed
    python scripts/changelog.py notes 4.32                     # text of the GitHub release, markdown
    python scripts/changelog.py server-check FILE              # a download of the server's CHANGELOG.md is usable

A note is a file changes/next/<pull request>.<kind>.md with one to three plain sentences about
what someone running the program will notice. changes/README.md has the rules.

changes/server/CHANGELOG.md is a copy of the CHANGELOG.md of CrowdGPT-Server, kept up to date by the
changelog workflow. When it is there the page shows the server's versions next to the client's.

Standard library only. It writes CHANGELOG.md, changes/next/ and the changelog pages under docs/,
and nothing else: the signed release files are never touched.
"""

from __future__ import annotations

import argparse
import fnmatch
import html
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GITHUB = "https://github.com/Vxtzq/CrowdGPT"
SERVER_GITHUB = "https://github.com/Vxtzq/CrowdGPT-Server"
SERVER_COPY = Path("changes") / "server" / "CHANGELOG.md"
SITE = "https://www.crowdgpt.net"
FIRST_VERSION = "0.5"  # the oldest version there is; below it the page needs no pointer
KINDS = ("new", "changed", "fixed", "removed", "security")
HEADINGS = {"new": "New", "changed": "Changed", "fixed": "Fixed", "removed": "Removed", "security": "Security"}
NOTE_NAME = re.compile(r"^(\d+(?:-\d+)*)\.(new|changed|fixed|removed|security)\.md$")
VERSION = re.compile(r"^\d+(?:\.\d+)*$")
MAX_NOTE = 400
INTERNAL_ONLY = "Internal changes only."  # a version with nothing people would notice
# Files that people running the program get. A pull request that changes one brings a note.
USER_FACING = (
    "client.py",
    "client.html",
    "crowdgpt/client/*",
    "crowdgpt/__init__.py",
    "crowdgpt/__main__.py",
    "installer.py",
    "uninstall.py",
    "install.sh",
    "install*.bat",
    "*.ps1",
    "Dockerfile",
    "docker-compose*.yml",
    "docker/*",
    "requirements*.txt",
)
# Commit titles that tell a reader nothing: a file name, an upload, a version number.
DULL_TITLE = re.compile(
    r"^((update|delete|create|rename) \S+|add files via upload|(client )?v?\d+(\.\d+)+\b.*)$", re.IGNORECASE
)
TITLE_KINDS = (
    ("fixed", re.compile(r"^(fix|stop|avoid|prevent|correct)", re.IGNORECASE)),
    ("new", re.compile(r"^(add|support|allow)", re.IGNORECASE)),
    ("removed", re.compile(r"^(remove|drop|delete)", re.IGNORECASE)),
)
MARKERS = {
    "versions": ("<!-- changelog:versions -->", "<!-- /changelog:versions -->"),
    "toc": ("<!-- changelog:toc -->", "<!-- /changelog:toc -->"),
}

# What the generated part of the page says in each language. The entries stay in English.
LANGS = {
    "en": {
        "dir": "",
        "kinds": ("New", "Changed", "Fixed", "Removed", "Security"),
        "latest": "Latest",
        "upcoming": "Not released yet",
        "next": "Next version",
        "toc_next": "next",
        "toc_older": "Older",
        "sep": ", ",
        "link": "Link to version {v}",
        "older": "Older versions are in the {link}.",
        "older_link": "history on GitHub",
        "months": (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        "short": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        "long_fmt": "{d} {m} {y}",
        "short_fmt": "{d} {m}",
        "client": "Client",
        "server": "Server",
        "server_intro": "Versions of the CrowdGPT server, the coordinator every client talks to. The numbers lead to the change on GitHub.",
        "server_older": "Earlier server changes are in the {link}.",
    },
    "pt": {
        "dir": "pt/",
        "kinds": ("Novo", "Alterado", "Corrigido", "Removido", "Segurança"),
        "latest": "Mais recente",
        "upcoming": "Ainda não publicada",
        "next": "Próxima versão",
        "toc_next": "próxima",
        "toc_older": "Mais antigas",
        "sep": ", ",
        "link": "Ligação para a versão {v}",
        "older": "As versões mais antigas estão no {link}.",
        "older_link": "histórico do GitHub",
        "months": (
            "janeiro",
            "fevereiro",
            "março",
            "abril",
            "maio",
            "junho",
            "julho",
            "agosto",
            "setembro",
            "outubro",
            "novembro",
            "dezembro",
        ),
        "short": ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"),
        "long_fmt": "{d} de {m} de {y}",
        "short_fmt": "{d} {m}",
        "client": "Cliente",
        "server": "Servidor",
        "server_intro": "Versões do servidor do CrowdGPT, o coordenador com que todos os clientes falam. Os números levam à alteração no GitHub.",
        "server_older": "As alterações anteriores do servidor estão no {link}.",
    },
    "es": {
        "dir": "es/",
        "kinds": ("Nuevo", "Cambiado", "Corregido", "Eliminado", "Seguridad"),
        "latest": "Última",
        "upcoming": "Aún no publicada",
        "next": "Próxima versión",
        "toc_next": "próxima",
        "toc_older": "Anteriores",
        "sep": ", ",
        "link": "Enlace a la versión {v}",
        "older": "Las versiones anteriores están en el {link}.",
        "older_link": "historial de GitHub",
        "months": (
            "enero",
            "febrero",
            "marzo",
            "abril",
            "mayo",
            "junio",
            "julio",
            "agosto",
            "septiembre",
            "octubre",
            "noviembre",
            "diciembre",
        ),
        "short": ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic"),
        "long_fmt": "{d} de {m} de {y}",
        "short_fmt": "{d} {m}",
        "client": "Cliente",
        "server": "Servidor",
        "server_intro": "Versiones del servidor de CrowdGPT, el coordinador con el que hablan todos los clientes. Los números llevan al cambio en GitHub.",
        "server_older": "Los cambios anteriores del servidor están en el {link}.",
    },
    "fr": {
        "dir": "fr/",
        "kinds": ("Nouveau", "Modifié", "Corrigé", "Supprimé", "Sécurité"),
        "latest": "Dernière",
        "upcoming": "Pas encore publiée",
        "next": "Prochaine version",
        "toc_next": "prochaine",
        "toc_older": "Plus anciennes",
        "sep": ", ",
        "link": "Lien vers la version {v}",
        "older": "Les versions plus anciennes sont dans l\u2019{link}.",
        "older_link": "historique sur GitHub",
        "months": (
            "janvier",
            "février",
            "mars",
            "avril",
            "mai",
            "juin",
            "juillet",
            "août",
            "septembre",
            "octobre",
            "novembre",
            "décembre",
        ),
        "short": ("janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."),
        "long_fmt": "{d} {m} {y}",
        "short_fmt": "{d} {m}",
        "client": "Client",
        "server": "Serveur",
        "server_intro": "Versions du serveur CrowdGPT, le coordinateur avec lequel tous les clients communiquent. Les numéros mènent à la modification sur GitHub.",
        "server_older": "Les modifications plus anciennes du serveur sont dans l\u2019{link}.",
    },
    "de": {
        "dir": "de/",
        "kinds": ("Neu", "Geändert", "Behoben", "Entfernt", "Sicherheit"),
        "latest": "Aktuell",
        "upcoming": "Noch nicht veröffentlicht",
        "next": "Nächste Version",
        "toc_next": "nächste",
        "toc_older": "Ältere",
        "sep": ", ",
        "link": "Link zu Version {v}",
        "older": "Ältere Versionen stehen im {link}.",
        "older_link": "Verlauf auf GitHub",
        "months": (
            "Januar",
            "Februar",
            "März",
            "April",
            "Mai",
            "Juni",
            "Juli",
            "August",
            "September",
            "Oktober",
            "November",
            "Dezember",
        ),
        "short": ("Jan.", "Feb.", "März", "Apr.", "Mai", "Juni", "Juli", "Aug.", "Sept.", "Okt.", "Nov.", "Dez."),
        "long_fmt": "{d}. {m} {y}",
        "short_fmt": "{d}. {m}",
        "client": "Client",
        "server": "Server",
        "server_intro": "Versionen des CrowdGPT-Servers, des Koordinators, mit dem jeder Client spricht. Die Nummern führen zur Änderung auf GitHub.",
        "server_older": "Ältere Änderungen am Server stehen im {link}.",
    },
    "zh": {
        "dir": "zh/",
        "kinds": ("新增", "变更", "修复", "移除", "安全"),
        "latest": "最新",
        "upcoming": "尚未发布",
        "next": "下一版本",
        "toc_next": "下一版",
        "toc_older": "更早",
        "sep": "，",
        "link": "链接到版本 {v}",
        "older": "更早的版本见{link}。",
        "older_link": "GitHub 上的历史记录",
        "months": tuple(f"{i}月" for i in range(1, 13)),
        "short": tuple(f"{i}月" for i in range(1, 13)),
        "long_fmt": "{y}年{m}{d}日",
        "short_fmt": "{m}{d}日",
        "client": "客户端",
        "server": "服务器",
        "server_intro": "CrowdGPT 服务器的版本，所有客户端都与这个协调服务器通信。编号链接到 GitHub 上的对应更改。",
        "server_older": "更早的服务器更改见{link}。",
    },
    "ja": {
        "dir": "ja/",
        "kinds": ("新機能", "変更", "修正", "削除", "セキュリティ"),
        "latest": "最新",
        "upcoming": "未リリース",
        "next": "次のバージョン",
        "toc_next": "次",
        "toc_older": "以前",
        "sep": "、",
        "link": "バージョン {v} へのリンク",
        "older": "それより前のバージョンは{link}にあります。",
        "older_link": "GitHub の履歴",
        "months": tuple(f"{i}月" for i in range(1, 13)),
        "short": tuple(f"{i}月" for i in range(1, 13)),
        "long_fmt": "{y}年{m}{d}日",
        "short_fmt": "{m}{d}日",
        "client": "クライアント",
        "server": "サーバー",
        "server_intro": "CrowdGPT サーバーのバージョンです。すべてのクライアントはこの調整サーバーと通信します。番号は GitHub 上の変更にリンクしています。",
        "server_older": "それより前のサーバーの変更は{link}にあります。",
    },
}


class ChangelogError(Exception):
    """Something in the notes or in CHANGELOG.md is not in the expected form."""


@dataclass
class Version:
    number: str
    day: str  # ISO date, AAAA-MM-DD
    note: str = ""  # optional paragraph under the heading
    items: dict = field(default_factory=dict)  # kind -> [entry text]


@dataclass
class Note:
    path: Path
    prs: tuple
    kind: str
    text: str  # as written, whitespace collapsed

    def entry(self) -> str:
        """The note as a CHANGELOG.md entry: the pull requests go inside the last sentence."""
        refs = ", ".join(f"#{n}" for n in self.prs)
        return f"{self.text[:-1]} ({refs})."


# ---------------------------------------------------------------------------------------------
# Reading and writing


def version_key(number: str) -> tuple:
    return tuple(int(part) for part in number.split("."))


def first_pr(entry: str) -> int:
    m = re.search(r"#(\d+)", entry)
    return int(m.group(1)) if m else 10**9


def text_problems(text: str) -> list:
    """Markup a note or an entry may not carry. Only `code` is allowed."""
    problems = []
    if "<" in text or ">" in text:
        problems.append("no HTML: write it out in words")
    if "](" in text or "http://" in text or "https://" in text:
        problems.append("no links: the pull request number is enough")
    if text.count("`") % 2:
        problems.append("a ` is not closed")
    if not text.endswith("."):
        problems.append("end with a full stop")
    return problems


def parse_changelog(text: str, name: str = "CHANGELOG.md") -> tuple:
    """(preamble, [Version]) from CHANGELOG.md. Raises ChangelogError naming the file and the line."""
    preamble, versions, cur, kind = [], [], None, None
    by_heading = {v: k for k, v in HEADINGS.items()}
    for no, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^## (\S+) - (\S+)$", line)
        if m:
            number, day = m.groups()
            if not VERSION.match(number):
                raise ChangelogError(f"{name}:{no}: {number!r} is not a version number")
            try:
                date.fromisoformat(day)
            except ValueError:
                raise ChangelogError(f"{name}:{no}: {day!r} is not a date (AAAA-MM-DD)") from None
            cur, kind = Version(number, day), None
            versions.append(cur)
            continue
        if cur is None:
            if line.startswith("#") and not line.startswith("# "):
                raise ChangelogError(f"{name}:{no}: expected '## <version> - <date>'")
            preamble.append(line)
            continue
        if not line.strip():
            continue
        m = re.match(r"^### (.+)$", line)
        if m:
            if m.group(1) not in by_heading:
                raise ChangelogError(f"{name}:{no}: unknown kind {m.group(1)!r}, use {', '.join(HEADINGS.values())}")
            new = by_heading[m.group(1)]
            if new in cur.items:
                raise ChangelogError(f"{name}:{no}: {m.group(1)} appears twice in {cur.number}")
            if cur.items and KINDS.index(new) < KINDS.index(list(cur.items)[-1]):
                raise ChangelogError(f"{name}:{no}: kinds go in the order {', '.join(HEADINGS.values())}")
            kind = new
            cur.items[kind] = []
            continue
        if line.startswith("- ") and kind:
            entry = line[2:].strip()
            for p in text_problems(entry):
                raise ChangelogError(f"{name}:{no}: {p}")
            cur.items[kind].append(entry)
            continue
        if kind is None and not line.startswith(("-", "#")):
            cur.note = f"{cur.note} {line.strip()}".strip()
            continue
        raise ChangelogError(f"{name}:{no}: unexpected line {line[:60]!r}")
    seen = set()
    for a, b in zip(versions, versions[1:]):
        if version_key(a.number) <= version_key(b.number):
            raise ChangelogError(f"{name}: {a.number} must come after {b.number} (newest first)")
    for v in versions:
        if v.number in seen:
            raise ChangelogError(f"{name}: {v.number} appears twice")
        seen.add(v.number)
    while preamble and not preamble[-1].strip():
        preamble.pop()
    return "\n".join(preamble), versions


def format_changelog(preamble: str, versions: list) -> str:
    out = [preamble.rstrip(), ""] if preamble.strip() else []
    for v in versions:
        out += [f"## {v.number} - {v.day}", ""]
        if v.note:
            out += [v.note, ""]
        for kind in KINDS:
            if v.items.get(kind):
                out.append(f"### {HEADINGS[kind]}")
                out += [f"- {e}" for e in v.items[kind]]
                out.append("")
    while out and not out[-1]:
        out.pop()
    return "\n".join(out) + "\n"


def read_notes(root: Path = ROOT) -> list:
    """Every note in changes/next/, checked. Raises ChangelogError listing all the problems."""
    folder = root / "changes" / "next"
    notes, problems = [], []
    for f in sorted(folder.glob("*")) if folder.is_dir() else []:
        if f.name in ("README.md", ".gitkeep"):
            continue
        m = NOTE_NAME.match(f.name)
        if not m:
            problems.append(f"{f.name}: name it <pull request>.<kind>.md, kinds are {', '.join(KINDS)}")
            continue
        raw = f.read_text(encoding="utf-8")
        text = " ".join(raw.split())
        if not text:
            problems.append(f"{f.name}: empty")
            continue
        if any(line.lstrip().startswith("#") for line in raw.splitlines()):
            problems.append(f"{f.name}: plain sentences only, no headings")
        if "(#" in text or re.search(r"(?<!\w)#\d", text):
            problems.append(f"{f.name}: leave out the pull request number, it comes from the file name")
        if len(text) > MAX_NOTE:
            problems.append(f"{f.name}: {len(text)} characters, keep it under {MAX_NOTE}")
        problems += [f"{f.name}: {p}" for p in text_problems(text)]
        notes.append(Note(f, tuple(int(n) for n in m.group(1).split("-")), m.group(2), text))
    if problems:
        raise ChangelogError("\n".join(problems))
    return notes


def read_server(root: Path = ROOT):
    """The server's versions from its copied CHANGELOG.md, or None when there is no copy."""
    path = root / SERVER_COPY
    if not path.exists():
        return None
    return parse_changelog(path.read_text(encoding="utf-8"), SERVER_COPY.as_posix())[1]


def client_version(root: Path = ROOT):
    try:
        m = re.search(r'^CLIENT_VERSION = "([^"]+)"', (root / "client.py").read_text(encoding="utf-8"), re.MULTILINE)
    except OSError:
        return None
    return m.group(1) if m and VERSION.match(m.group(1)) else None


def _write(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return True


# ---------------------------------------------------------------------------------------------
# Commands


def _git(root: Path, *args) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def unnoted(signed: str, root: Path = ROOT) -> list:
    """(kind, entry) for every commit pushed straight to main since the version before `signed`
    that changed files people get and brought no note. The entry is the title of the commit.

    Pull requests are left out: the check asked them for a note or a maintainer said none is needed."""

    def version(commit):
        return _git(root, "show", f"{commit}:docs/version.txt").split("\n", 1)[0].strip()

    number = version(signed)
    older = _git(root, "log", "--format=%H", signed, "--", "docs/version.txt.sig").split()
    before = next((c for c in older if version(c) != number), None)
    if before is None:
        return []
    found = []
    log = _git(root, "log", "--first-parent", "--reverse", "--format=%H%x1f%P%x1f%s", f"{before}..{signed}")
    for line in log.splitlines():
        commit, parents, title = line.split("\x1f")
        title = " ".join(title.split()).rstrip(".")
        if " " in parents or re.search(r"\(#\d+\)$", title) or DULL_TITLE.match(title):
            continue
        files = _git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", commit).splitlines()
        if any(f.startswith("changes/next/") for f in files):
            continue
        entry = f"{title[:1].upper()}{title[1:]}."
        if any(fnmatch.fnmatch(f, pat) for f in files for pat in USER_FACING) and not text_problems(entry):
            found.append((next((k for k, starts in TITLE_KINDS if starts.match(title)), "changed"), entry))
    return found


def release(number: str, day: str, root: Path = ROOT, only=None, signed=None) -> bool:
    """Move the notes into the section of `number` in CHANGELOG.md and delete them.

    `only` limits it to these note file names (the notes present in the signed commit).
    `signed` is that commit. With it, a new version also lists the commits that came without a
    note by their titles. Later runs leave the section alone, so it can be rewritten by hand.
    A version that is already there (a new signature of the same version) keeps its date and
    gets the new notes added. Returns True when CHANGELOG.md changed."""
    if not VERSION.match(number):
        raise ChangelogError(f"{number!r} is not a version number")
    try:
        date.fromisoformat(day)
    except ValueError:
        raise ChangelogError(f"{day!r} is not a date (AAAA-MM-DD)") from None
    path = root / "CHANGELOG.md"
    preamble, versions = parse_changelog(path.read_text(encoding="utf-8"))
    notes = [n for n in read_notes(root) if only is None or n.path.name in only]
    target = next((v for v in versions if v.number == number), None)
    changed = False
    if target is None:
        target = Version(number, day)
        versions.append(target)
        versions.sort(key=lambda v: version_key(v.number), reverse=True)
        changed = True
        for kind, entry in unnoted(signed, root) if signed else []:
            rows = target.items.setdefault(kind, [])
            if entry not in rows:
                rows.append(entry)
    for n in notes:
        rows = target.items.setdefault(n.kind, [])
        if n.entry() not in rows:
            rows.append(n.entry())
            changed = True
    for kind in target.items:
        target.items[kind].sort(key=first_pr)
    if not any(target.items.values()) and not target.note:
        target.note = INTERNAL_ONLY
    elif any(target.items.values()) and target.note == INTERNAL_ONLY:
        target.note = ""
    if changed:
        _write(path, format_changelog(preamble, versions))
    for n in notes:
        n.path.unlink()
    return changed


def anchor(number, prefix: str = "") -> str:
    return prefix + ("v" + number.replace(".", "-") if number else "next")


def inline(text: str, repo: str = GITHUB) -> str:
    """An entry as HTML: `code`, typographic apostrophes, #123 linked to its pull request in repo."""
    out = []
    for i, part in enumerate(text.split("`")):
        if i % 2:
            out.append(f"<code>{html.escape(part)}</code>")
            continue
        t = html.escape(part, quote=False).replace("'", "\u2019")
        out.append(re.sub(r"(?<![\w&;/])#(\d+)\b", lambda m: f'<a href="{repo}/pull/{m.group(1)}">{m.group(1)}</a>', t))
    return "".join(out)


def nice_date(day: str, lang: str, short: bool = False) -> str:
    d, L = date.fromisoformat(day), LANGS[lang]
    months = L["short"] if short else L["months"]
    return L["short_fmt" if short else "long_fmt"].format(d=d.day, m=months[d.month - 1], y=d.year)


def _section(v: Version, lang: str, latest: bool, upcoming: bool, prefix: str = "", repo: str = GITHUB) -> str:
    L, vid = LANGS[lang], anchor(v.number, prefix)
    en = "" if lang == "en" else ' lang="en"'
    num = html.escape(v.number or L["next"])
    head = f'<span class="rel-num">{num}</span>'
    if upcoming:
        head += f'<span class="rel-badge upcoming">{L["upcoming"]}</span>'
    else:
        head += f'<time datetime="{v.day}">{nice_date(v.day, lang)}</time>'
        if latest:
            head += f'<span class="rel-badge">{L["latest"]}</span>'
    label = html.escape(L["link"].format(v=v.number or L["next"]))
    parts = [
        f'<section class="rel{" rel-next" if upcoming else ""}" aria-labelledby="{vid}">',
        f'<h2 id="{vid}">{head}<a class="anchor" href="#{vid}" aria-label="{label}">#</a></h2>',
    ]
    if v.note:
        parts.append(f'<p class="rel-note"{en}>{inline(v.note, repo)}</p>')
    for i, kind in enumerate(KINDS):
        if v.items.get(kind):
            parts.append(f'<h3 class="rel-kind">{L["kinds"][i]}</h3>')
            parts.append(f"<ul{en}>" + "".join(f"<li>{inline(e, repo)}</li>" for e in v.items[kind]) + "</ul>")
    parts.append("</section>")
    return "\n".join(parts)


def upcoming_version(versions: list, notes: list, root: Path = ROOT):
    """The notes not released yet as a Version, numbered when client.py already says which."""
    if not notes:
        return None
    nxt = client_version(root)
    if nxt and versions and version_key(nxt) <= version_key(versions[0].number):
        nxt = None
    items = {}
    for n in sorted(notes, key=lambda n: n.prs):
        items.setdefault(n.kind, []).append(n.entry())
    return Version(nxt or "", "", items={k: items[k] for k in KINDS if k in items})


RECENT_LINES = 8  # release lines listed one by one in the side list, the older ones are grouped


def release_line(number: str) -> tuple:
    """4.33, 4.33.0 and 4.33.1 are one release line, a version and its fixes."""
    return version_key(number)[:2]


def toc_items(versions: list, lang: str) -> list:
    """The side list. One line per release line for the newest RECENT_LINES, each pointing at its
    newest version, then the rest grouped by major number (a range for the current major)."""
    L = LANGS[lang]
    lines = []
    for v in versions:
        if lines and lines[-1][0] == release_line(v.number):
            lines[-1][1].append(v)
        else:
            lines.append((release_line(v.number), [v]))
    items = []
    for key, vs in lines[:RECENT_LINES]:
        label = ".".join(str(n) for n in key)
        items.append(
            f'<li><a href="#{anchor(vs[0].number)}">{label}{L["sep"]}{nice_date(vs[0].day, lang, short=True)}</a></li>'
        )
    rest = [v for _, vs in lines[RECENT_LINES:] for v in vs]
    if not rest:
        return items
    items.append(f'<li class="rel-toc-head">{html.escape(L["toc_older"])}</li>')
    listed = {key[0] for key, _ in lines[:RECENT_LINES]}
    groups = []
    for v in rest:
        major = version_key(v.number)[0]
        if groups and groups[-1][0] == major:
            groups[-1][1].append(v)
        else:
            groups.append((major, [v]))
    for major, vs in groups:
        if major not in listed:
            label = f"{major}.x"
        elif len(vs) == 1:
            label = vs[0].number
        else:
            label = f"{vs[-1].number} \u2013 {vs[0].number}"
        items.append(
            f'<li><a href="#{anchor(vs[0].number)}">{label} <span class="rel-toc-count">({len(vs)})</span></a></li>'
        )
    return items


def server_parts(server: list, lang: str) -> tuple:
    """The server panel and its lines in the side list. Ids start with server- so they never clash
    with the client's."""
    L = LANGS[lang]
    blocks = [f'<p class="rel-intro">{html.escape(L["server_intro"])}</p>']
    blocks += [
        _section(v, lang, latest=(i == 0), upcoming=False, prefix="server-", repo=SERVER_GITHUB)
        for i, v in enumerate(server)
    ]
    link = f'<a href="{SERVER_GITHUB}/commits/main">{L["older_link"]}</a>'
    blocks.append(f'<p class="rel-older">{L["server_older"].format(link=link)}</p>')
    toc = [f'<li class="rel-toc-server rel-toc-head">{html.escape(L["server"])}</li>']
    toc += [
        f'<li class="rel-toc-server"><a href="#{anchor(v.number, "server-")}">{v.number}{L["sep"]}'
        f"{nice_date(v.day, lang, short=True)}</a></li>"
        for v in server
    ]
    return blocks, toc


def page_parts(versions: list, upcoming, lang: str, server=None) -> dict:
    L = LANGS[lang]
    blocks, toc = [], []
    if upcoming:
        blocks.append(_section(upcoming, lang, latest=False, upcoming=True))
        name = f"{upcoming.number}{L['sep']}{L['toc_next']}" if upcoming.number else L["next"]
        toc.append(f'<li><a href="#{anchor(upcoming.number)}">{html.escape(name)}</a></li>')
    for i, v in enumerate(versions):
        blocks.append(_section(v, lang, latest=(i == 0), upcoming=False))
    toc += toc_items(versions, lang)
    if versions and versions[-1].number != FIRST_VERSION:
        link = f'<a href="{GITHUB}/commits/main/docs/version.txt">{L["older_link"]}</a>'
        blocks.append(f'<p class="rel-older">{L["older"].format(link=link)}</p>')
    if server:
        sblocks, stoc = server_parts(server, lang)
        tabs = (
            f'<div class="rel-tabs"><a class="rel-tab" href="#client">{html.escape(L["client"])}</a>'
            f'<a class="rel-tab" href="#server">{html.escape(L["server"])}</a></div>'
        )
        blocks = [
            tabs,
            '<div class="rel-panel" id="client">',
            *blocks,
            "</div>",
            '<div class="rel-panel" id="server">',
            *sblocks,
            "</div>",
        ]
        toc += stoc
    return {"versions": "\n".join(blocks), "toc": "".join(toc)}


def fill(page: str, parts: dict, where: str) -> str:
    for key, (start, end) in MARKERS.items():
        pattern = re.compile(re.escape(start) + r".*?" + re.escape(end), re.DOTALL)
        if len(pattern.findall(page)) != 1:
            raise ChangelogError(f"{where}: needs exactly one {start} ... {end}")
        page = pattern.sub(lambda _, start=start, key=key, end=end: f"{start}\n{parts[key]}\n{end}", page)
    return page


def feed(versions: list, server=None) -> str:
    entries = []
    rows = [(v, "CrowdGPT", "", GITHUB) for v in versions]
    rows += [(v, "CrowdGPT server", "server-", SERVER_GITHUB) for v in server or ()]
    rows.sort(key=lambda r: r[0].day, reverse=True)  # newest first, the order kept on the same day
    for v, name, prefix, repo in rows:
        body = (f"<p>{inline(v.note, repo)}</p>" if v.note else "") + "".join(
            f"<h3>{HEADINGS[k]}</h3><ul>" + "".join(f"<li>{inline(e, repo)}</li>" for e in v.items[k]) + "</ul>"
            for k in KINDS
            if v.items.get(k)
        )
        url = f"{SITE}/changelog/#{anchor(v.number, prefix)}"
        entries.append(
            f"<entry><title>{name} {v.number}</title><id>{url}</id>"
            f'<link href="{url}"/><updated>{v.day}T00:00:00Z</updated>'
            f'<content type="html">{html.escape(body)}</content></entry>'
        )
    updated = rows[0][0].day if rows else "2026-01-01"
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<feed xmlns="http://www.w3.org/2005/Atom">'
        f"<title>CrowdGPT versions</title><id>{SITE}/changelog/</id>"
        f'<link href="{SITE}/changelog/"/><link rel="self" href="{SITE}/changelog/feed.xml"/>'
        f"<updated>{updated}T00:00:00Z</updated><author><name>CrowdGPT</name></author>"
        + "\n".join(entries)
        + "</feed>\n"
    )


def render(root: Path = ROOT) -> list:
    """Rewrite the generated parts of the changelog page in every language, and the feed.
    Returns the files that changed."""
    _, versions = parse_changelog((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    upcoming = upcoming_version(versions, read_notes(root), root)
    server = read_server(root)
    pages = {lang: root / "docs" / L["dir"] / "changelog" / "index.html" for lang, L in LANGS.items()}
    missing = [p.relative_to(root).as_posix() for p in pages.values() if not p.exists()]
    if missing:
        raise ChangelogError("missing page: " + ", ".join(missing))
    changed = []
    for lang, path in pages.items():
        rel = path.relative_to(root).as_posix()
        if _write(path, fill(path.read_text(encoding="utf-8"), page_parts(versions, upcoming, lang, server), rel)):
            changed.append(path)
    feed_path = root / "docs" / "changelog" / "feed.xml"
    if _write(feed_path, feed(versions, server)):
        changed.append(feed_path)
    return changed


def notes_markdown(number: str, root: Path = ROOT) -> str:
    _, versions = parse_changelog((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    v = next((v for v in versions if v.number == number), None)
    if v is None:
        raise ChangelogError(f"{number} is not in CHANGELOG.md")
    out = [v.note, ""] if v.note else []
    for kind in KINDS:
        if v.items.get(kind):
            out += [f"### {HEADINGS[kind]}"] + [f"- {e}" for e in v.items[kind]] + [""]
    out.append(f"Every version: {SITE}/changelog/#{anchor(number)}")
    return "\n".join(out) + "\n"


def needs_note(base: str, head: str, root: Path = ROOT) -> list:
    """The user-facing files a change touches when it brings no note ([] when all is well)."""

    def diff(*extra):
        out = subprocess.run(
            ["git", "diff", "--name-only", f"{base}...{head}", *extra],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [p for p in out.splitlines() if p]

    touched = [p for p in diff() if any(fnmatch.fnmatch(p, pat) for pat in USER_FACING)]
    notes = [p for p in diff("--", "changes/next") if Path(p).name not in ("README.md", ".gitkeep")]
    return [] if notes else touched


def check(root: Path = ROOT) -> str:
    _, versions = parse_changelog((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    notes = read_notes(root)
    server = read_server(root)
    extra = "" if server is None else f", {len(server)} server versions in {SERVER_COPY.as_posix()}"
    return f"OK: {len(versions)} versions in CHANGELOG.md, {len(notes)} notes for the next one{extra}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("needs-note")
    p.add_argument("--base", required=True)
    p.add_argument("--head", required=True)
    p = sub.add_parser("release")
    p.add_argument("version")
    p.add_argument("date")
    p.add_argument("--only", nargs="*", help="note file names to use (default: all)")
    p.add_argument("--signed", help="the signed commit, to list the commits that came without a note")
    sub.add_parser("render")
    p = sub.add_parser("notes")
    p.add_argument("version")
    p = sub.add_parser("server-check")
    p.add_argument("file")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            print(check())
        elif a.cmd == "needs-note":
            touched = needs_note(a.base, a.head)
            if touched:
                print(
                    "This change touches files that people running the program get:\n  "
                    + "\n  ".join(touched)
                    + "\nAdd a note in changes/next/ (see changes/README.md), or ask a maintainer"
                    " for the 'no changelog' label if nobody will notice it."
                )
                return 1
            print("OK: no note needed, or the note is there")
        elif a.cmd == "release":
            only = None if a.only is None else {Path(n).name for n in a.only}
            print(
                "CHANGELOG.md updated" if release(a.version, a.date, only=only, signed=a.signed) else "Nothing to add"
            )
        elif a.cmd == "render":
            for path in render():
                print("wrote", path.relative_to(ROOT).as_posix())
        elif a.cmd == "notes":
            sys.stdout.write(notes_markdown(a.version))
        elif a.cmd == "server-check":
            text = Path(a.file).read_text(encoding="utf-8")
            print(f"OK: {len(parse_changelog(text, a.file)[1])} server versions")
    except (ChangelogError, OSError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
