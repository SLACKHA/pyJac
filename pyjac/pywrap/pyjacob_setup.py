from setuptools import setup, Extension
import distutils.ccompiler

from Cython.Distutils import build_ext
import parallel_compiler as pcc
import numpy
import os

sources = ['/home/bte010/pyJac/pyjac/pywrap/pyjacob_wrapper.pyx']
includes = ['/home/bte010/pyJac/out/']

distutils.ccompiler.CCompiler.compile = pcc.parallel_compile

ext_modules=[Extension("pyjacob",
     sources=sources,
     include_dirs=includes + [numpy.get_include()],
     extra_compile_args=['-frounding-math', '-fsignaling-nans'],
     language='c',
     extra_objects=[os.path.join('build/temp.linux-x86_64-3.14', '/home/bte010/pyJac/build/temp.linux-x86_64-3.14/libc_pyjac.a')]
     )]

setup(
    name='pyjacob',
    ext_modules=ext_modules,
    cmdclass={'build_ext': build_ext}
)
