import pytest


def pytest_addoption(parser):
    parser.addoption("--run-embedding-evaluation", action="store_true", default=False,
                     help="Run the 25-question evaluation with the local CUDA model.")
    parser.addoption("--run-qdrant-integration", action="store_true", default=False,
                     help="Use local Qdrant with isolated collections and Mock embeddings.")
    parser.addoption("--run-mysql-integration", action="store_true", default=False,
                     help="Run session tests against an isolated disposable Compose MySQL database.")
    parser.addoption(
        "--run-llm-integration",
        action="store_true",
        default=False,
        help="Run optional live model checks using local configuration (may incur API charges).",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "local_embedding: optional local model evaluation")
    config.addinivalue_line("markers", "llm_integration: optional paid model integration")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "local_embedding" in item.keywords and not config.getoption("--run-embedding-evaluation"):
            item.add_marker(pytest.mark.skip(reason="Requires --run-embedding-evaluation"))
    if config.getoption("--run-llm-integration"):
        return
    skip = pytest.mark.skip(reason="Requires explicit --run-llm-integration")
    for item in items:
        if "llm_integration" in item.keywords:
            item.add_marker(skip)
