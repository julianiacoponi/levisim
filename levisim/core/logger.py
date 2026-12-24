"""
levisim's loguru logger and opt-in logging configuration

Without a ``LEVISIM_LOG_*`` environment variable, importing `levisim` (or `levisim.core.logger`) is
intentionally polite:

- It never calls ``logger.remove(0)`` on the process-global loguru logger, so a host application's
  existing loguru sinks are left completely untouched.
- It never creates ``~/.levisim/logs/levisim.jsonl`` on import.

To configure console and/or file logging explicitly, call :func:`configure_logging` (or
:func:`set_console_level`), or set ``LEVISIM_LOG_LEVEL`` (e.g. ``INFO``, ``DEBUG``, ``WARNING``,
``OFF``) / ``LEVISIM_LOG_FILE=1`` in the environment before import. Setting a console level, in
either way, replaces loguru's default stderr handler (id 0).

The logger carries DEBUG/INFO diagnostics (and ERROR records just before raising); conditions the
user should act on are issued as a `LevisimWarning` (levisim.core.warnings) instead.
"""

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

from loguru import logger


__all__ = [
    'logger',
    'configure_logging',
    'set_console_level',
    'current_log_file',
    'default_log_dir',
    'log_record_to_dict',
    'log_record_to_json',
]


DEFAULT_CONSOLE_LEVEL = 'WARNING'
FILE_LEVEL = 'DEBUG'
LOG_FILE_NAME = 'levisim.jsonl'
LOG_FILE_ROTATION = '10 MB'
LOG_FILE_RETENTION = 5  # rotated files kept, besides the live one

# loguru handler ids of the sinks this module added, so they can be replaced without touching
# any sink a user added themselves
_handler_ids: dict[str, int | None] = {'console': None, 'file': None}
_console_level: str | int | None = None
_log_file: Path | None = None

_FALSE_STRINGS = {'', '0', 'false', 'no', 'off'}
_OFF_LEVELS = {'OFF', 'NONE'}


# ------------------------------------------------------------------------------------------------
# flat JSON record formatting for opt-in structured logging
# ------------------------------------------------------------------------------------------------
def log_record_to_dict(record: dict[str, Any]) -> dict[str, Any]:
    """
    Flattens a loguru record into a JSON-serialisable dict.

    Keys: timestamp (ISO 8601 with UTC offset), level, level_no, message, name (the logging
    module's dotted path), module, function, line, file, process, thread, plus ``extra`` (anything
    bound with ``logger.bind``) and ``exception`` (the formatted traceback) when present.
    """
    document: dict[str, Any] = {
        'timestamp': record['time'].isoformat(),
        'level': record['level'].name,
        'level_no': record['level'].no,
        'message': record['message'],
        'name': record['name'],
        'module': record['module'],
        'function': record['function'],
        'line': record['line'],
        'file': record['file'].name,
        'process': record['process'].id,
        'thread': record['thread'].name,
    }
    extra = {k: v for k, v in record['extra'].items() if not k.startswith('_levisim')}
    if extra:
        document['extra'] = extra
    if record['exception'] is not None:
        exc_type, exc_value, exc_traceback = record['exception']
        document['exception'] = ''.join(
            traceback.format_exception(exc_type, exc_value, exc_traceback)
        )
    return document


def log_record_to_json(record: dict[str, Any]) -> str:
    """The record as one line of JSON (no newline), deterministic for a given record."""
    return json.dumps(
        log_record_to_dict(record), ensure_ascii=False, sort_keys=True, default=str,
        separators=(',', ':'),
    )


def _json_line_format(record: dict[str, Any]) -> str:
    record['extra']['_levisim_json'] = log_record_to_json(record)
    return '{extra[_levisim_json]}\n'


# ------------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------------
def _normalise_level(level: str | int | None) -> str | int | None:
    """An upper-case loguru level name or int, or None for 'off'; ValueError if unknown."""
    if level is None:
        return None
    if isinstance(level, str):
        level = level.strip()
        if level.lstrip('-').isdigit():
            level = int(level)
        else:
            level = level.upper()
            if level in _OFF_LEVELS:
                return None
            logger.level(level)  # raises ValueError for a name loguru does not know
    if isinstance(level, bool) or not isinstance(level, (int, str)):
        raise TypeError(f'a log level must be a level name or an int, not {level!r}')
    if isinstance(level, int) and level < 0:
        raise ValueError(f'a log level must be a non-negative int, not {level}')
    return level


def _console_level_from(environ: dict[str, str] | os._Environ[str]) -> str:
    level = environ.get('LEVISIM_LOG_LEVEL', '').strip()
    if level:
        return level
    if environ.get('LEVISIM_LOG_TO_CONSOLE', '').strip().lower() not in _FALSE_STRINGS:
        return 'TRACE'
    return DEFAULT_CONSOLE_LEVEL


def default_log_dir(environ: dict[str, str] | os._Environ[str] | None = None) -> Path:
    """$LEVISIM_LOG_DIR, or ~/.levisim/logs."""
    environ = os.environ if environ is None else environ
    if environ.get('LEVISIM_LOG_DIR'):
        return Path(environ['LEVISIM_LOG_DIR']).expanduser()
    return Path.home() / '.levisim' / 'logs'


def _remove_handler(name: str) -> None:
    handler_id = _handler_ids[name]
    _handler_ids[name] = None
    if handler_id is not None:
        try:
            logger.remove(handler_id)
        except ValueError:  # already removed, e.g. by a user's logger.remove()
            pass


def set_console_level(level: str | int | None, *, json: bool = False) -> str | int | None:
    """
    Sets the level of levisim's console (stderr) log sink at any time.

    Also removes loguru's built-in default stderr handler (id 0, level DEBUG), as
    :func:`configure_logging` does, so the level set here is the one that shows.

    Args:
        level: a loguru level name (case-insensitive: 'TRACE', 'DEBUG', 'INFO', 'SUCCESS',
            'WARNING', 'ERROR', 'CRITICAL'), an int severity, or None / 'OFF' for no console output.
        json: if True, emit one JSON object per line to stderr instead of human-readable text.

    Returns:
        The level now in use (None when off).

    Raises:
        ValueError: for a level loguru does not know (the console sink is left unchanged).
    """
    global _console_level
    normalised = _normalise_level(level)
    try:
        logger.remove(0)
    except ValueError:  # already removed
        pass
    _remove_handler('console')
    if normalised is not None:
        logger.enable('levisim')
        kwargs: dict[str, Any] = {'level': normalised}
        if json:
            kwargs['format'] = _json_line_format
        _handler_ids['console'] = logger.add(sys.stderr, **kwargs)
    _console_level = normalised
    return normalised


def current_log_file() -> Path | None:
    """The path of the log file being written, or None if there is no file sink."""
    return _log_file


def _is_writable_log_path(path: str | Path) -> bool:
    """True if `path` (or its nearest existing ancestor directory) is writable without creating files."""
    path = Path(path)
    if path.exists():
        return path.is_file() and os.access(path, os.W_OK)
    ancestor = path.parent
    while not ancestor.exists():
        parent = ancestor.parent
        if parent == ancestor:
            return False
        ancestor = parent
    return ancestor.is_dir() and os.access(ancestor, os.W_OK | os.X_OK)


def _add_file_sink(
    path: str | Path,
    level: str | int = FILE_LEVEL,
    rotation: str | None = LOG_FILE_ROTATION,
    retention: int | str | None = LOG_FILE_RETENTION,
    *,
    json: bool = True,
) -> int | None:
    """Adds a file sink at `path` (opened lazily on first record); returns handler id or None."""
    try:
        path = Path(path)
        if not _is_writable_log_path(path):
            return None
        kwargs: dict[str, Any] = {
            'level': level,
            'rotation': rotation,
            'retention': retention,
            'encoding': 'utf-8',
            'delay': True,
        }
        if json:
            kwargs['format'] = _json_line_format
        return logger.add(str(path), **kwargs)
    except Exception:  # unwritable directory, read-only home, odd path: no file sink, no noise
        return None


def configure_logging(
    level: str | int | None = DEFAULT_CONSOLE_LEVEL,
    file: bool | str | Path | None = None,
    *,
    json: bool = False,
    file_level: str | int = FILE_LEVEL,
    rotation: str | None = LOG_FILE_ROTATION,
    retention: int | str | None = LOG_FILE_RETENTION,
    remove_default: bool = True,
) -> dict[str, Any]:
    """
    Opt-in logging configuration for levisim.

    Args:
        level: Console (stderr) log level ('TRACE', 'DEBUG', 'INFO', 'WARNING', 'ERROR',
            'CRITICAL', int severity, or None / 'OFF' to disable console logging).
        file: Optional file sink. Pass ``True`` to log to ``$LEVISIM_LOG_DIR/levisim.jsonl``
            (default ``~/.levisim/logs/levisim.jsonl``), a path string / :class:`pathlib.Path` to
            write to that file, or ``None`` / ``False`` (default) for no file sink.
        json: If True, format console output (and file output) as structured JSON lines. When
            ``file`` ends with ``.jsonl`` (including ``file=True``), file output uses JSON lines
            even when ``json=False``.
        file_level: Minimum severity written to the file sink (default ``'DEBUG'``).
        rotation: Loguru rotation policy for the file sink (default ``'10 MB'``).
        retention: Loguru retention policy for rotated files (default ``5``).
        remove_default: If True (default), remove loguru's built-in default stderr handler (id 0)
            so console messages are not printed twice.

    Returns:
        Dict with keys ``'level'`` and ``'file'`` describing the active configuration.
    """
    global _log_file
    if remove_default:
        try:
            logger.remove(0)
        except ValueError:
            pass

    active_level = set_console_level(level, json=json)

    _remove_handler('file')
    _log_file = None
    if file is not None and file is not False:
        if file is True:
            try:
                path: Path | None = default_log_dir() / LOG_FILE_NAME
            except Exception:
                path = None
        else:
            path = Path(file).expanduser()
        if path is not None:
            use_json_file = json or path.suffix == '.jsonl'
            norm_file_level = _normalise_level(file_level)
            if norm_file_level is not None:
                logger.enable('levisim')
                _handler_ids['file'] = _add_file_sink(
                    path,
                    level=norm_file_level,
                    rotation=rotation,
                    retention=retention,
                    json=use_json_file,
                )
                if _handler_ids['file'] is not None:
                    _log_file = path

    return {'level': active_level, 'file': _log_file}


def _configure(environ: dict[str, str] | os._Environ[str] | None = None) -> None:
    """
    (Re)builds levisim's sinks from environment variables (``LEVISIM_LOG_LEVEL``,
    ``LEVISIM_LOG_TO_CONSOLE``, ``LEVISIM_LOG_FILE``, ``LEVISIM_LOG_DIR``).

    Unlike earlier versions, bare import does NOT remove loguru's default sink 0 or open a file
    sink unless the user explicitly opted in via environment variables or :func:`configure_logging`;
    instead it calls ``logger.disable('levisim')`` (Loguru's library convention) so host apps are
    never hijacked and notebooks stay quiet.
    """
    global _log_file
    environ = os.environ if environ is None else environ

    has_console_env = bool(environ.get('LEVISIM_LOG_LEVEL', '').strip()) or (
        environ.get('LEVISIM_LOG_TO_CONSOLE', '').strip().lower() not in _FALSE_STRINGS
    )
    has_file_env = environ.get('LEVISIM_LOG_FILE', '').strip().lower() not in _FALSE_STRINGS

    if not has_console_env and not has_file_env:
        # Polite library default on import: leave handler 0 alone, do not create ~/.levisim/logs/,
        # and silence levisim's own records until the user opts in via configure_logging() or env.
        _remove_handler('console')
        _remove_handler('file')
        _log_file = None
        logger.disable('levisim')
        return

    logger.enable('levisim')
    if has_console_env:
        try:
            logger.remove(0)
        except ValueError:
            pass
        level = _console_level_from(environ)
        try:
            set_console_level(level)
        except (ValueError, TypeError):
            print(
                f'levisim: LEVISIM_LOG_LEVEL={level!r} is not a log level;'
                f' using {DEFAULT_CONSOLE_LEVEL} for the console.',
                file=sys.stderr,
            )
            set_console_level(DEFAULT_CONSOLE_LEVEL)

    _remove_handler('file')
    _log_file = None
    if has_file_env:
        try:
            path: Path | None = default_log_dir(environ) / LOG_FILE_NAME
        except Exception:
            path = None
        if path is not None:
            _handler_ids['file'] = _add_file_sink(path, json=True)
            if _handler_ids['file'] is not None:
                _log_file = path


# Only configure sinks at import time when the user explicitly opted in via LEVISIM_LOG_* env vars.
_configure()
