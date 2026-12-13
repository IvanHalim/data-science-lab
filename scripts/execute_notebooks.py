"""Execute each notebook in a fresh kernel, fail on any cell error, save outputs."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient


def execute_inprocess(path):
    """Use a real IPython kernel without sockets, in a dedicated worker process."""
    from ipykernel.inprocess.manager import InProcessKernelManager

    notebook = nbformat.read(path, as_version=4)
    manager = InProcessKernelManager()
    manager.start_kernel()
    client = manager.client()
    client.start_channels()

    def execute(source, cell=None):
        message_id = client.execute(source, store_history=cell is not None, silent=cell is None)
        error = None
        while True:
            message = client.get_iopub_msg(timeout=10)
            kind, content = message["msg_type"], message["content"]
            parent = message.get("parent_header", {}).get("msg_id")
            # Some in-process kernels send stdout/stderr without a parent id.
            # This worker runs one cell at a time and drains each request to idle.
            if parent != message_id and not (kind == "stream" and parent is None):
                continue
            if kind == "status" and content.get("execution_state") == "idle":
                break
            if cell is None:
                if kind == "error":
                    error = content
                continue
            if kind == "execute_input":
                cell.execution_count = content["execution_count"]
            elif kind == "clear_output":
                cell.outputs = []
            elif kind in {"stream", "display_data", "execute_result", "error"}:
                cell.outputs.append(nbformat.v4.output_from_msg(message))
                if kind == "error":
                    error = content
        if error is not None:
            raise RuntimeError(f"Notebook cell failed: {error['ename']}: {error['evalue']}")

    try:
        execute("%matplotlib inline")
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
                execute(cell.source, cell)
        notebook.metadata["execution_verification"] = {
            "engine": "ipykernel.inprocess in a fresh subprocess",
            "errors": 0,
            "python": sys.version.split()[0],
        }
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
    finally:
        client.stop_channels()
        manager.shutdown_kernel()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Seconds per cell (jupyter) or per notebook (inprocess)",
    )
    parser.add_argument("--only", help="Filename substring to select notebooks")
    parser.add_argument(
        "--transport",
        choices=["tcp", "ipc"],
        default="tcp",
        help="Use ipc on Unix hosts where local TCP sockets are unavailable",
    )
    parser.add_argument(
        "--engine",
        choices=["jupyter", "inprocess"],
        default="jupyter",
        help="inprocess uses isolated subprocesses and no kernel sockets",
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        execute_inprocess(args.worker)
        return
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "notebooks").glob("*.ipynb"))
    if args.only:
        paths = [path for path in paths if args.only in path.name]
    if not paths:
        parser.error("No matching notebooks")
    start = perf_counter()
    for path in paths:
        print(f"Executing {path.name}", flush=True)
        if args.engine == "inprocess":
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", str(path)],
                cwd=root / "notebooks",
                timeout=args.timeout,
                check=True,
                env={**os.environ, "PYDEVD_DISABLE_FILE_VALIDATION": "1"},
            )
            continue
        notebook = nbformat.read(path, as_version=4)
        with tempfile.TemporaryDirectory(prefix="dslab-kernel-") as socket_dir:
            manager = AsyncKernelManager(
                kernel_name="python3",
                transport=args.transport,
                ip=str(Path(socket_dir) / "kernel") if args.transport == "ipc" else "127.0.0.1",
            )
            client = NotebookClient(
                notebook,
                km=manager,
                timeout=args.timeout,
                kernel_name="python3",
                resources={"metadata": {"path": str(root / "notebooks")}},
            )
            client.execute(cleanup_kc=True)
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
    print(
        f"Executed {len(paths)} notebooks in {perf_counter() - start:.1f}s with {sys.version.split()[0]}"
    )


if __name__ == "__main__":
    main()
