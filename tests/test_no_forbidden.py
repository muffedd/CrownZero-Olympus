from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ["openai", "anthropic", "requests.post", "api_key", "API_KEY"]
EXCLUDE_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache"}
SOURCE_EXT = {".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".sh", ".txt"}
SELF = Path(__file__).resolve()


def test_no_forbidden():
    hits = []
    for path in ROOT.rglob("*"):
        if any(part in EXCLUDE_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if not path.is_file() or path.suffix not in SOURCE_EXT or path.resolve() == SELF:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for word in FORBIDDEN:
            if word in text:
                hits.append(f"{path.relative_to(ROOT)}: {word}")
    assert not hits, "forbidden strings found:\n" + "\n".join(hits)
