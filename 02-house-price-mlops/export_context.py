import os
from pathlib import Path

output_name = "repo_context_final.md"
root = Path(".")

exclude_dirs = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "mlruns",
    "mlartifacts",
    "data",
    "artifacts",
    "notebooks",
    "docs",
    ".ipynb_checkpoints",
}
exclude_files = {
    ".env",
    "mlflow.db",
    "mlflow.db-shm",
    "mlflow.db-wal",
    output_name,
    "export_context.py",
}
allowed_ext = {".py", ".yml", ".yaml", ".toml", ".txt", ".md", ".json", ".example"}
allowed_exact = {"Dockerfile", ".env.example", ".gitignore", ".dockerignore"}

selected = []
for current, dirnames, filenames in os.walk(root):
    dirnames[:] = sorted(d for d in dirnames if d not in exclude_dirs)
    for name in sorted(filenames):
        if name in exclude_files or name.startswith("repo_context"):
            continue
        path = Path(current) / name
        rel_str = path.relative_to(root).as_posix()
        if rel_str.startswith("reports/drift/") and path.suffix.lower() == ".json":
            continue
        if path.suffix.lower() in allowed_ext or name in allowed_exact:
            selected.append(path)

selected.sort(key=lambda p: p.relative_to(root).as_posix())

lines = ["# Final Repository Context Snapshot\n", "## ASSET INVENTORY (FILENAMES ONLY)\n"]
for asset_dir in ["docs/screenshots", "reports/drift/figures", "notebooks", "data/raw"]:
    folder = root / asset_dir
    if folder.exists():
        names = sorted(p.name for p in folder.iterdir() if p.is_file())
        lines.append(f"- **{asset_dir}/**: {', '.join(names)}\n")

fence = "`" * 3
for path in selected:
    rel_str = path.relative_to(root).as_posix()
    ext = path.suffix.lstrip(".").lower() or "text"
    content = path.read_text(encoding="utf-8", errors="replace")
    lines.append(f"\n---\n## FILE: {rel_str}\n{fence}{ext}\n{content}\n{fence}\n")

out_path = root / output_name
out_path.write_text("".join(lines), encoding="utf-8")
size_kb = out_path.stat().st_size / 1024
print(f"Selesai: {output_name} ({size_kb:.1f} KB, {len(selected)} file)")