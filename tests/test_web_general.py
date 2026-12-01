"""Tests for shared levisim-web features: mobile UX, light/dark themes, Arial xmgrace, spectrogram,
3D caution warning sign, and clickable bench schematic sticker."""

from pathlib import Path
import shutil
import subprocess
import pytest

STATIC_DIR = Path(__file__).resolve().parents[1] / 'levisim' / 'web' / 'static'


def test_shared_js_modules_syntax():
    if shutil.which('node') is None:
        pytest.skip('node not installed')
    shared_js = sorted((STATIC_DIR / 'shared').glob('*.js'))
    assert len(shared_js) >= 5
    for path in shared_js:
        res = subprocess.run(['node', '--check', str(path)], capture_output=True, text=True)
        assert res.returncode == 0, f'JS syntax error in {path}: {res.stderr}'


def test_xmgrace_uses_arial_font():
    text = (STATIC_DIR / 'shared' / 'monitor_screen.js').read_text(encoding='utf-8')
    assert "font: 'Arial, Helvetica, sans-serif'" in text


def test_spectrogram_and_reset_key_present():
    text = (STATIC_DIR / 'shared' / 'monitor_screen.js').read_text(encoding='utf-8')
    assert 'setSpectrogram(' in text
    assert 'resetSpectrogram(' in text
    assert 'spectrogramResetKey' in text
    assert '_drawSpectrogramPanel(' in text


def test_warning_sign_and_bench_sticker_exported():
    bench = (STATIC_DIR / 'shared' / 'optics_bench.js').read_text(encoding='utf-8')
    assert 'export function createWarningSign(' in bench
    assert 'export function createBenchSticker(' in bench


def test_light_mode_and_mobile_css_present():
    css = (STATIC_DIR / 'shared' / 'lab_ui.css').read_text(encoding='utf-8')
    assert 'body.theme-light' in css
    assert '@media (max-width: 900px)' in css
    common = (STATIC_DIR / 'shared' / 'lab_common.js').read_text(encoding='utf-8')
    assert 'window.innerWidth <= 900' in common
    assert 'applyLabThemeToScene' in common
