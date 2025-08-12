'''
This file contains a few functions that are best used as decorators e.g. to catch errors or profile functions.
'''

import os
import functools
from line_profiler import LineProfiler
profiler = LineProfiler()

def CatchFileNotFoundError(function):
    ''' 
    Catch FileNotFoundError and create the directory if it doesn't exist;
    if the error is not caused by a missing directory, raise the error 
    '''

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except FileNotFoundError as e:
            path = str(e).split("'")[1]
            if os.path.isfile(path):
                raise e
            else:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                result = function(*args, **kwargs)
        return result
    return wrapper

def CatchEmptySpecError(function):
    ''' Catch errors related to empty spectra (e.g. no continuum data around the line) and return None instead '''

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            result = function(*args, **kwargs)
        except Exception as e:
            if str(e) == 'Spectrum flux is empty or None.':
                result = None
            else:
                raise e
        return result
    return wrapper

def profile(function):
    ''' Profile a function using line_profiler '''

    @functools.wraps(function)
    def inner(*args, **kwargs):
        profiler.add_function(function)
        profiler.enable_by_count()
        profiler.print_stats()
        return function(*args, **kwargs)
    return inner