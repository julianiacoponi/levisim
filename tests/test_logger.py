"""
Tests of levisim's logging configuration (`levisim/core/logger.py`):
- polite import defaults (no global `logger.remove(0)` hijacking, no auto `~/.levisim/logs/levisim.jsonl`)
- opt-in `configure_logging(level=..., file=..., json=...)` and `LEVISIM_LOG_LEVEL`
- `set_console_level`, JSON-lines file sink, rotation, and unwritable log directory handling
"""
import importlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from levisim.core.logger import (
    configure_logging,
    current_log_file,
    logger,
    set_console_level,
)

log_module = importlib.import_module('levisim.core.logger')

REQUIRED_KEYS = {'timestamp', 'level', 'message', 'module', 'function', 'line'}


@pytest.fixture
def sinks():
    """Applies an environment to levisim's sinks; restores pytest's default WARNING console after."""
    yield log_module._configure
    log_module._configure()


def read_json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------
# console & environment opt-in
# ------------------------------------------------------------------------------------------------
def test_configure_logging_shows_warnings_but_not_info_by_default(sinks, capfd):
    configure_logging(level='WARNING', file=None)
    logger.info('quiet-info')
    logger.warning('loud-warning')
    err = capfd.readouterr().err
    assert 'loud-warning' in err
    assert 'quiet-info' not in err
    assert current_log_file() is None


@pytest.mark.parametrize('environment, shown, hidden', [
    ({'LEVISIM_LOG_LEVEL': 'info'}, 'info', 'debug'),
    ({'LEVISIM_LOG_LEVEL': 'DEBUG'}, 'debug', 'trace'),
    ({'LEVISIM_LOG_TO_CONSOLE': '1'}, 'trace', None),
    ({'LEVISIM_LOG_TO_CONSOLE': '1', 'LEVISIM_LOG_LEVEL': 'SUCCESS'}, 'success', 'info'),
])
def test_console_level_from_environment(sinks, capfd, environment, shown, hidden):
    sinks(environment)
    getattr(logger, shown)(f'shown-{shown}')
    if hidden:
        getattr(logger, hidden)(f'hidden-{hidden}')
    err = capfd.readouterr().err
    assert f'shown-{shown}' in err
    if hidden:
        assert f'hidden-{hidden}' not in err


def test_console_off_from_environment(sinks, capfd):
    sinks({'LEVISIM_LOG_LEVEL': 'OFF'})
    logger.critical('nothing-on-the-console')
    assert 'nothing-on-the-console' not in capfd.readouterr().err


def test_unknown_level_in_environment_falls_back_to_warning(sinks, capfd):
    sinks({'LEVISIM_LOG_LEVEL': 'LOUD'})
    logger.info('quiet-info')
    logger.warning('loud-warning')
    err = capfd.readouterr().err
    assert "LEVISIM_LOG_LEVEL='LOUD' is not a log level" in err
    assert 'loud-warning' in err and 'quiet-info' not in err


def test_set_console_level_at_runtime(sinks, capfd):
    configure_logging(level='WARNING')
    assert set_console_level('debug') == 'DEBUG'
    logger.debug('now-debug-shows')
    assert set_console_level(None) is None
    logger.error('console-is-off')
    assert set_console_level('OFF') is None
    assert set_console_level(20) == 20
    logger.info('int-level-works')
    err = capfd.readouterr().err
    assert 'now-debug-shows' in err
    assert 'console-is-off' not in err
    assert 'int-level-works' in err


def test_set_console_level_rejects_an_unknown_level_and_keeps_the_sink(sinks, capfd):
    configure_logging(level='WARNING')
    with pytest.raises(ValueError):
        set_console_level('LOUDER')
    logger.warning('still-there')
    assert 'still-there' in capfd.readouterr().err


def test_exports_and_no_elk_symbols():
    assert 'configure_logging' in log_module.__all__
    assert 'set_console_level' in log_module.__all__
    assert 'current_log_file' in log_module.__all__
    assert not hasattr(log_module, 'elastic_search_client')
    assert not hasattr(log_module, 'send_to_elasticsearch')
    import levisim.core
    assert levisim.core.configure_logging is configure_logging
    assert levisim.core.set_console_level is set_console_level


# ------------------------------------------------------------------------------------------------
# opt-in file & JSON logging
# ------------------------------------------------------------------------------------------------
def test_configure_logging_file_sink_writes_flat_json_lines(sinks, tmp_path):
    path = tmp_path / 'levisim.jsonl'
    info = configure_logging(level='WARNING', file=path, json=True)
    assert info['file'] == path
    assert current_log_file() == path

    logger.trace('trace-not-in-file')
    logger.debug('debug-in-file')
    logger.bind(run=7).info('info-with-extra')
    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception('error-with-traceback')

    records = read_json_lines(path)
    messages = [r['message'] for r in records]
    assert messages == ['debug-in-file', 'info-with-extra', 'error-with-traceback']
    for record in records:
        assert REQUIRED_KEYS <= set(record)
        assert record['module'] == 'test_logger'
        assert isinstance(record['line'], int)
        assert '_levisim_json' not in record.get('extra', {})
    assert [r['level'] for r in records] == ['DEBUG', 'INFO', 'ERROR']
    assert records[1]['extra'] == {'run': 7}
    assert 'ZeroDivisionError' in records[2]['exception']


def test_unwritable_log_directory_means_no_file_sink_and_no_noise(sinks, tmp_path, capfd):
    blocker = tmp_path / 'not-a-directory'
    blocker.write_text('')
    configure_logging(level='WARNING', file=blocker / 'logs' / 'levisim.jsonl')
    logger.warning('still-on-the-console')
    assert current_log_file() is None
    err = capfd.readouterr().err
    assert 'still-on-the-console' in err
    assert 'Logging error' not in err and 'Traceback' not in err


@pytest.mark.skipif(os.name != 'posix' or (hasattr(os, 'geteuid') and os.geteuid() == 0),
                    reason='needs POSIX permissions, and root ignores them')
def test_read_only_log_directory_means_no_file_sink(sinks, tmp_path, capfd):
    read_only = tmp_path / 'read-only'
    read_only.mkdir()
    read_only.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        configure_logging(level='WARNING', file=read_only / 'levisim.jsonl')
        logger.warning('fine')
        assert current_log_file() is None
        assert 'Logging error' not in capfd.readouterr().err
    finally:
        read_only.chmod(stat.S_IRWXU)


def test_file_sink_rotates_and_keeps_only_the_newest_files(tmp_path):
    path = tmp_path / 'levisim.jsonl'
    handler_id = log_module._add_file_sink(path, rotation='2 KB', retention=2, json=True)
    assert handler_id is not None
    try:
        for i in range(200):
            logger.bind(i=i).debug('rotation filler message number {}', i)
    finally:
        logger.remove(handler_id)
    files = sorted(tmp_path.glob('levisim*.jsonl'))
    assert path in files
    assert 2 <= len(files) <= 3
    for file in files:
        for record in read_json_lines(file):
            assert record['message'].startswith('rotation filler message number')


def test_default_log_directory(monkeypatch, tmp_path):
    assert log_module.default_log_dir({'LEVISIM_LOG_DIR': str(tmp_path)}) == tmp_path
    monkeypatch.setenv('HOME', str(tmp_path))
    assert log_module.default_log_dir({}) == tmp_path / '.levisim' / 'logs'


# ------------------------------------------------------------------------------------------------
# polite import-time defaults in a fresh interpreter
# ------------------------------------------------------------------------------------------------
def test_fresh_import_is_polite_no_handler0_removal_no_auto_file(tmp_path):
    """Importing levisim / levisim.core.logger leaves loguru handler 0 intact and opens no log file."""
    repo_root = str(Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if not k.startswith('LEVISIM_')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in (repo_root, env.get('PYTHONPATH')) if p)
    env['LEVISIM_LOG_DIR'] = str(tmp_path)
    script = (
        'from loguru import logger as host_logger\n'
        'assert 0 in host_logger._core.handlers\n'
        'import levisim\n'
        'from levisim.core.logger import current_log_file\n'
        'assert 0 in host_logger._core.handlers, "handler 0 was hijacked!"\n'
        'assert current_log_file() is None\n'
        'print("POLITE_OK")\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    assert 'POLITE_OK' in result.stdout
    assert not (tmp_path / 'levisim.jsonl').exists()


def test_set_console_level_replaces_loguru_default_handler(tmp_path):
    """After set_console_level('ERROR'), building a MultiTrap prints nothing: loguru's default DEBUG
    handler 0 is removed, as configure_logging does (#172)"""
    repo_root = str(Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if not k.startswith('LEVISIM_')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in (repo_root, env.get('PYTHONPATH')) if p)
    env['LEVISIM_LOG_DIR'] = str(tmp_path)
    script = (
        'import warnings\n'
        'warnings.simplefilter("ignore")\n'  # LevisimWarnings are not log records
        'from levisim.core.logger import set_console_level\n'
        'set_console_level("ERROR")\n'
        'from levisim.multiphysics.multitrap import MultiTrap\n'
        'MultiTrap(num_traps=2, Cartesian_axes_per_trap=2)\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=120, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stderr == ''


def test_fresh_import_honors_levisim_log_level_env(tmp_path):
    repo_root = str(Path(__file__).resolve().parents[1])
    env = {k: v for k, v in os.environ.items() if not k.startswith('LEVISIM_')}
    env['PYTHONPATH'] = os.pathsep.join(p for p in (repo_root, env.get('PYTHONPATH')) if p)
    env['LEVISIM_LOG_LEVEL'] = 'WARNING'
    script = (
        'from levisim.core.logger import logger, current_log_file\n'
        'logger.info("INFO-MARK")\n'
        'logger.warning("WARNING-MARK")\n'
        'print("LOG_FILE:" + str(current_log_file()))\n'
    )
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    assert 'WARNING-MARK' in result.stderr
    assert 'INFO-MARK' not in result.stderr
    assert 'LOG_FILE:None' in result.stdout
