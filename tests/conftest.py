import pytest

from traq.collect import collect
from traq.data.fixture import make_fixture
from traq.generation import MockBackend
from traq.retrieval import InMemoryRetriever


def build_examples(n: int, seed: int = 0, n_samples: int = 10):
    questions, corpus = make_fixture(n, seed=seed)
    return collect(
        questions, InMemoryRetriever(corpus), MockBackend(seed), top_k=3, n_samples=n_samples
    )


@pytest.fixture(scope="session")
def small_examples():
    return build_examples(50)


@pytest.fixture(scope="session")
def large_examples():
    return build_examples(400)
