import os
import functools
from line_profiler import LineProfiler

profiler = LineProfiler()

def CatchFileNotFoundError(function):
    ''' Catch FileNotFoundError and create the directory if it doesn't exist;
        if the error is not caused by a missing directory, raise the error '''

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

def profile(function):
    ''' Profile a function using line_profiler '''

    @functools.wraps(function)
    def inner(*args, **kwargs):
        profiler.add_function(function)
        profiler.enable_by_count()
        profiler.print_stats()
        return function(*args, **kwargs)
    return inner