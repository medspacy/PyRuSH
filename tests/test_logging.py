"""PyRuSH debug logging is off by default and, when enabled, shows the boundary decisions.

- importing PyRuSH and running the spaCy component prints nothing by default, in the main process and in
  nlp.pipe(n_process>1) worker processes, which re-import PyRuSH and don't inherit the parent's loguru handlers;
- when the application opts in with logger.enable("PyRuSH") (or PYRUSH_DEBUG=1), the per-token boundary decisions
  are logged with the token text. That text may be PHI, so the opt-in must stay explicit.
"""
import os
import subprocess
import sys
import textwrap

import pytest
import spacy
from loguru import logger

import PyRuSH  # noqa: F401  registers the medspacy_pyrush factory

# A made-up token standing in for PHI; it must not show up in log output unless logging is enabled.
MARKER = "Zyxwvutsrq"
TEXT = (f"Patient {MARKER} denies chest pain. He was seen in clinic today.\n\n"
        f"Vitals stable.   Follow up with {MARKER} in 2 weeks.\nMeds: aspirin 81 mg daily.\n")


def _run_script(tmp_path, body, env_extra=None):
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
    env = {k: v for k, v in os.environ.items() if k != "PYRUSH_DEBUG"}
    # Make the subprocess (and its spawned workers) import the same PyRuSH as this test process.
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(PyRuSH.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [pkg_root, env.get("PYTHONPATH")]))
    env.update(env_extra or {})
    result = subprocess.run([sys.executable, str(script)], cwd=str(tmp_path), capture_output=True, text=True,
                            timeout=300, env=env)
    assert result.returncode == 0, result.stderr
    return result


def _write_ini(tmp_path, content):
    (tmp_path / "config").mkdir(exist_ok=True)
    (tmp_path / "config" / "logging.ini").write_text(textwrap.dedent(content))


def _ini(level_line):
    return f"[loggers]\nkeys=root\n\n[logger_root]\n{level_line}\nhandlers=\n"


_RUN = """
        docs = list(build(True).pipe([TEXT] * 2, n_process=2, batch_size=1))
        assert len(docs) == 2
        """


def _logged(result):
    output = result.stdout + result.stderr
    return "marked as sentence start" in output or "Sentence start guesses" in output


@pytest.mark.parametrize("ini, env, expected", [
    # ini decides when present and valid, regardless of PYRUSH_DEBUG
    (_ini("level=DEBUG"), None, True),
    (_ini("level=debug"), None, True),
    (_ini("level = DEBUG "), None, True),
    (_ini("level=DEBUG"), "0", True),
    (_ini("level=INFO"), "1", False),
    (_ini("level=WARNING"), "1", False),
    (_ini("level=WARNING"), None, False),
    # unusable ini falls back to PYRUSH_DEBUG
    (_ini("# no level"), "1", True),
    (_ini("# no level"), None, False),
    ("this is [not an ini", "1", True),
    ("this is [not an ini", None, False),
    # no ini: PYRUSH_DEBUG alone decides
    (None, "1", True),
    (None, None, False),
])
def test_config_logging_ini_precedence(tmp_path, ini, env, expected):
    if ini is not None:
        _write_ini(tmp_path, ini)
    result = _run_script(tmp_path, _RUN, env_extra={"PYRUSH_DEBUG": env} if env is not None else None)
    assert _logged(result) is expected, result.stdout + result.stderr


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


def test_env_var_enables_logging_in_worker_processes(tmp_path):
    result = _run_script(tmp_path, """
        docs = list(build(True).pipe([TEXT] * 2, n_process=2, batch_size=1))
        assert len(docs) == 2
        """, env_extra={"PYRUSH_DEBUG": "1"})
    output = result.stdout + result.stderr
    assert "marked as sentence start" in output or "Sentence start guesses" in output, output


def test_enable_logging_helper_enables_logging_in_worker_processes(tmp_path):
    result = _run_script(tmp_path, """
        PyRuSH.enable_logging()
        docs = list(build(True).pipe([TEXT] * 2, n_process=2, batch_size=1))
        assert len(docs) == 2
        """)
    output = result.stdout + result.stderr
    assert "marked as sentence start" in output or "Sentence start guesses" in output, output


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
def test_boundary_decisions_logged_with_text_when_enabled(pyrush_debug_messages, merge_gaps, max_sentence_length):
    nlp = spacy.blank("en")
    nlp.add_pipe("medspacy_pyrush", config={"merge_gaps": merge_gaps, "max_sentence_length": max_sentence_length})
    doc = nlp(TEXT)
    pyrush = [m for m in pyrush_debug_messages if m.startswith("PyRuSH")]
    assert any("marked as sentence start" in m or "Mark sentence start" in m for m in pyrush), pyrush_debug_messages
    # Token text is included, so a boundary can be traced by eye.
    assert any(f"'{MARKER}'" in m for m in pyrush) or any("'Patient'" in m for m in pyrush), pyrush_debug_messages
    # Logging must not change the segmentation.
    quiet = spacy.blank("en")
    quiet.add_pipe("medspacy_pyrush", config={"merge_gaps": merge_gaps, "max_sentence_length": max_sentence_length})
    logger.disable("PyRuSH")
    expected = [s.text for s in quiet(TEXT).sents]
    logger.enable("PyRuSH")
    assert [s.text for s in doc.sents] == expected


def test_rush_enable_logger_logs_rule_matches(pyrush_debug_messages):
    rush = PyRuSH.RuSH(os.path.join(os.path.dirname(__file__), "..", "conf", "rush_rules.tsv"), enable_logger=True)
    rush.segToSentenceSpans(TEXT)
    assert any("Rule" in m for m in pyrush_debug_messages), pyrush_debug_messages