"""
The one step of the build that pyproject.toml cannot describe. The notebooks and the Fortran engine of `levisim.examples` lie
beside levisim/ in the repository; here they are written into levisim/examples/ of the wheel and of the source distribution.
"""
import runpy
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

write_examples = runpy.run_path(str(Path(__file__).resolve().parent / 'levisim' / 'examples' / '__init__.py'))['_write_examples']


class BuildWithExamples(build_py):
    def run(self):
        super().run()
        if not self.editable_mode:      # an editable install uses the clone, which has them
            write_examples(Path(self.build_lib, 'levisim', 'examples'))


class SourcesWithExamples(sdist):
    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        write_examples(Path(base_dir, 'levisim', 'examples'))


setup(cmdclass={'build_py': BuildWithExamples, 'sdist': SourcesWithExamples})
