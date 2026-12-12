"""PyRuSH must not write document text to logs.

PyRuSH runs on clinical notes, which often contain protected health information. These tests check that:
- importing PyRuSH and running the spaCy component prints nothing by default, in the main process and in
  nlp.pipe(n_process>1) worker processes, which re-import PyRuSH and don't inherit the parent's loguru handlers;
- when the application opts in with logger.enable("PyRuSH"), the sentencizer still logs no token text.
"""
import subprocess
import sys
import textwrap

import pytest
import spacy
from loguru import logger

import PyRuSH  # noqa: F401  registers the medspacy_pyrush factory

# A made-up token standing in for PHI; it must never show up in log output.
MARKER = "Zyxwvutsrq"
TEXT = (f"Patient {MARKER} denies chest pain. He was seen in clinic today.\n\n"
        f"Vitals stable.   Follow up with {MARKER} in 2 weeks.\nMeds: aspirin 81 mg daily.\n")


def _run_script(tmp_path, body):
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(f"""
        import spacy
        import PyRuSH
        TEXT = {TEXT!r}

        def build(merge_gaps):
            nlp = spacy.blank("en")
            nlp.add_pipe("medspacy_pyrush", config={{"merge_gaps": merge_gaps}})
            return nlp

        if __name__ == "__main__":
        """) + textwrap.indent(textwrap.dedent(body), "    "))
    # Run outside the repo so the installed (compiled) package is imported, not the source tree.
    result = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0, result.stderr
    return result


def test_nothing_logged_by_default(tmp_path):
    result = _run_script(tmp_path, """
        for merge_gaps in (False, True):
            build(merge_gaps)(TEXT)
        """)
    output = result.stdout + result.stderr
    assert MARKER not in output
    assert "PyRuSH" not in output, output


def test_nothing_logged_by_default_in_worker_processes(tmp_path):
    result = _run_script(tmp_path, """
        from loguru import logger
        logger.remove()  # only affects this process, not spawned workers
        for merge_gaps in (False, True):
            docs = list(build(merge_gaps).pipe([TEXT] * 4, n_process=2, batch_size=2))
            assert len(docs) == 4
        """)
    output = result.stdout + result.stderr
    assert MARKER not in output
    assert "PyRuSH" not in output, output


@pytest.fixture
def pyrush_debug_messages():
    messages = []
    logger.enable("PyRuSH")
    sink_id = logger.add(messages.append, level="DEBUG", format="{name} | {message}")
    try:
        yield messages
    finally:
        logger.remove(sink_id)
        logger.disable("PyRuSH")


@pytest.mark.parametrize("merge_gaps", [False, True])
@pytest.mark.parametrize("max_sentence_length", [None, 20])
def test_no_token_text_logged_when_enabled(pyrush_debug_messages, merge_gaps, max_sentence_length):
    nlp = spacy.blank("en")
    nlp.add_pipe("medspacy_pyrush", config={"merge_gaps": merge_gaps, "max_sentence_length": max_sentence_length})
    nlp(TEXT)
    pyrush = [m for m in pyrush_debug_messages if m.startswith("PyRuSH")]
    # The opt-in still produces per-document messages, so the check below is meaningful.
    assert any("sentence start token indices" in m for m in pyrush), pyrush_debug_messages
    for message in pyrush:
        assert MARKER not in message
        assert "denies" not in message
