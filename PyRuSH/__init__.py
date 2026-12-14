# ******************************************************************************
#  MIT License
#
#  Copyright (c) 2020 Jianlin Shi
#
#  Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
#  files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
#  modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
#  Software is furnished to do so, subject to the following conditions:
#
#  The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
#
#  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
#  WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
#  COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
#  ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
# ******************************************************************************
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os as _os

from loguru import logger as _logger

# PyRuSH is a library: following loguru's guidance, its log messages are off unless the application opts in
# with `logger.enable("PyRuSH")`. Disabling at import also keeps them off in spawned worker processes
# (nlp.pipe(n_process>1)), which re-import PyRuSH and do not inherit the parent's handler configuration.
# Setting the environment variable PYRUSH_DEBUG=1 skips the disable, and is inherited by worker processes.
#
# Backward compatibility: if `<cwd>/config/logging.ini` exists it takes precedence over PYRUSH_DEBUG; logging is
# enabled only when its [logger_root] level is DEBUG. Worker processes share the cwd, so they pick up the same file.
def _debug_from_ini():
    import configparser

    path = _os.path.join(_os.getcwd(), "config", "logging.ini")
    if not _os.path.isfile(path):
        return None
    parser = configparser.RawConfigParser()
    try:
        parser.read(path)
        return parser.get("logger_root", "level").strip().upper() == "DEBUG"
    except (configparser.Error, OSError, UnicodeError):
        return None


_ini_debug = _debug_from_ini()
if _ini_debug is None:
    _ini_debug = _os.environ.get("PYRUSH_DEBUG", "").lower() in ("1", "true", "yes", "on")
if not _ini_debug:
    _logger.disable("PyRuSH")


def enable_logging():
    """Turn on PyRuSH debug logging, including in worker processes started afterwards (nlp.pipe(n_process>1))."""
    _os.environ["PYRUSH_DEBUG"] = "1"
    _logger.enable("PyRuSH")


def disable_logging():
    """Turn PyRuSH debug logging back off, including for worker processes started afterwards."""
    _os.environ.pop("PYRUSH_DEBUG", None)
    _logger.disable("PyRuSH")


from .PyRuSHSentencizer import PyRuSHSentencizer
from .RuSH import RuSH, BEGIN, END
__version__ = '1.0.14rc3'



