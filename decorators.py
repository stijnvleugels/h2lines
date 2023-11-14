import os

def CatchFileNotFoundError(function):
    ''' Catch FileNotFoundError and create the directory if it doesn't exist;
        used for the plotting functions as decorator 
    '''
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