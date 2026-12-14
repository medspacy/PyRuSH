PyRuSH
=========



PyRuSH is the python implementation of `RuSH <https://github.com/jianlins/RuSH>`_ (**Ru** le-based sentence **S** egmenter using **H** ashing), which is originally developed using Java. RuSH is an efficient, reliable, and easy adaptable rule-based sentence segmentation solution. It is specifically designed to handle the telegraphic written text in clinical note. It leverages a nested hash table to execute simultaneous rule processing, which reduces the impact of the rule-base growth on execution time and eliminates the effect of rule order on accuracy.

If you wish to cite RuSH in a publication, please use:

Jianlin Shi ; Danielle Mowery ; Kristina M. Doing-Harris ; John F. Hurdle.RuSH: a Rule-based Segmentation Tool Using Hashing for Extremely Accurate Sentence Segmentation of Clinical Text. AMIA Annu Symp Proc. 2016: 1587.

The full text can be found `here <https://knowledge.amia.org/amia-63300-1.3360278/t005-1.3362920/f005-1.3362921/2495498-1.3363244/2495498-1.3363247?timeStamp=1479743941616>`_.



Installation
------------

    pip install PyRuSH


How to use
------------

A standalone RuSH class is available to be directly used in your code. From 1.0.4, pyRush adopt spaCy 3.x api to initiate an component.

    >>> from PyRuSH import RuSH
    >>> input_str = "The patient was admitted on 03/26/08\n and was started on IV antibiotics elevation" +\
    >>>              ", was also counseled to minimizing the cigarette smoking. The patient had edema\n\n" +\
    >>>              "\n of his bilateral lower extremities. The hospital consult was also obtained to " +\
    >>>              "address edema issue question was related to his liver hepatitis C. Hospital consult" +\
    >>>              " was obtained. This included an ultrasound of his abdomen, which showed just mild " +\
    >>>              "cirrhosis. "
    >>> rush = RuSH('../conf/rush_rules.tsv')
    >>> sentences=rush.segToSentenceSpans(input_str)
    >>> for sentence in sentences:
    >>>     print("Sentence({0}-{1}):\t>{2}<".format(sentence.begin, sentence.end, input_str[sentence.begin:sentence.end]))
    
Spacy Componentized PyRuSH
---------------------------
Start from version 1.0.3, PyRuSH adds Spacy compatible Sentencizer component: PyRuSHSentencizer.

    >>> from PyRuSH import PyRuSHSentencizer
    >>> from spacy.lang.en import English
    >>> nlp = English()
    >>> nlp.add_pipe("medspacy_pyrush")
    >>> doc = nlp("This is a sentence. This is another sentence.")
    >>> print('\n'.join([str(s) for s in doc.sents]))
    

    
Logging
---------------------------
PyRuSH logs through `loguru <https://github.com/Delgan/loguru>`_ and, from 1.0.14, its logger is disabled at import,
so nothing is written to stderr unless you opt in:

    >>> from loguru import logger
    >>> logger.enable("PyRuSH")

The spaCy component logs every per-token boundary decision (with the token text) and the per-document sentence-start
indices, so a wrong boundary can be traced by eye. ``RuSH(..., enable_logger=True)`` additionally logs matched rules
and sentence text for rule debugging; it also requires ``logger.enable("PyRuSH")``. The logged text can contain
protected health information, so do not enable logging on such documents.

``logger.enable("PyRuSH")`` only affects the current process. Worker processes started by ``nlp.pipe(n_process>1)``
re-import PyRuSH and stay silent. To enable logging from code in the workers too, call
``PyRuSH.enable_logging()`` before creating the pipeline's workers (it sets ``PYRUSH_DEBUG=1``, which the workers
inherit, and enables the logger); ``PyRuSH.disable_logging()`` reverses it.

Alternatively, set the environment variable ``PYRUSH_DEBUG=1`` before starting Python. PyRuSH then skips the
import-time disable, in the main process and in every worker process, with no code change. Accepted values are
``1``, ``true``, ``yes`` and ``on``; any other value or leaving it unset keeps logging off.

- Linux/macOS: ``PYRUSH_DEBUG=1 python my_script.py``
- Windows PowerShell: ``$env:PYRUSH_DEBUG = "1"; python my_script.py``
- Windows cmd: ``set PYRUSH_DEBUG=1 && python my_script.py``

For backward compatibility, a logging config file also works. If ``config/logging.ini`` exists under the current
working directory, it takes precedence over ``PYRUSH_DEBUG``: PyRuSH logging is enabled only when the
``[logger_root]`` ``level`` is ``DEBUG`` (case-insensitive), and any other level keeps it off, even if
``PYRUSH_DEBUG=1``. If the file is missing, has no ``[logger_root]`` level, or cannot be parsed, ``PYRUSH_DEBUG`` is
used. Worker processes share the working directory, so they follow the same file. The repository's
``conf/logging.ini`` is an example; copy it to ``config/logging.ini``.

The messages go to loguru's handlers (stderr by default), so set up a handler as usual if you need a file or a
different level.


A Colab Notebook Demo
---------------------------
Feel free to try this runnable `Colab notebook Demo <https://colab.research.google.com/drive/1gX9MzZTQiPw8G3x_vUwZbiSXGtbI0uIX?usp=sharing>`_

Revision History
----------------

**1.0.14rc3 (unreleased)**

- ``config/logging.ini`` in the working directory, when present, takes precedence over ``PYRUSH_DEBUG`` for enabling
  PyRuSH logging (``[logger_root] level=DEBUG`` enables it), keeping existing logging.ini setups working.
- CI: the pytest matrix runs on push and is pinned to ``ubuntu-24.04``.

**1.0.14rc2**

- The PyRuSH loguru logger is now disabled at import (``logger.enable("PyRuSH")`` to opt in). Previously every
  document was logged at DEBUG to stderr by default, including document text, and also in ``nlp.pipe`` worker processes.
- The Cython sentencizer keeps its detailed per-token boundary logging (with token text), but the messages are only
  built when logging is enabled. Set ``PYRUSH_DEBUG=1`` to enable logging in ``nlp.pipe`` worker processes too.

**1.0.11 (2025-09-02)**

- Improved sentence splitting logic: Sentences are now split at the last token before exceeding the max length, ensuring no chunk exceeds the specified limit.
- Edge case handling: Trailing whitespaces (caused by spacy sentence labeling mechanism) can be optionally split into a separate sentence (merge_gaps=False) to avoid necessarily long sentences.

**1.0.9 (2024-10-27)**

- Initial release with spaCy 3.x compatibility and core RuSH logic.
- Added Spacy-compatible PyRuSHSentencizer component.
