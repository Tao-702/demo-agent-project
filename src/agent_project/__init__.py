from argparse import ArgumentParser


def main() -> None:
    import uvicorn

    parser = ArgumentParser(description="Start the local Agent Project workbench.")
    parser.add_argument("--port", type=int, default=8000, metavar="PORT")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    uvicorn.run("agent_project.main:app", host="127.0.0.1", port=args.port, access_log=False)
