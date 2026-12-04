from pathlib import Path
from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).parent.resolve()
mcp = FastMCP("filesystem")


def _safe_path(relative_path: str) -> Path:
    target = (BASE_DIR / relative_path).resolve()
    if BASE_DIR not in target.parents and target != BASE_DIR:
        raise ValueError("Access outside the workspace directory is not allowed.")
    return target


@mcp.tool()
def list_directory(path: str = ".") -> list[str]:
    """List files and folders inside a workspace directory."""
    target = _safe_path(path)
    return sorted(p.name for p in target.iterdir())


@mcp.tool()
def read_file(path: str) -> str:
    """Read a UTF-8 text file inside the workspace."""
    target = _safe_path(path)
    return target.read_text(encoding="utf-8")


@mcp.tool()
def write_file(path: str, content: str) -> str:
    """Write UTF-8 text content to a file inside the workspace."""
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {target.relative_to(BASE_DIR)}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
