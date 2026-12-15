"""Created on: May 2, 2023
Credit: Antonio Addis (IPAC)"""
import os
import sys
import logging
from pathlib import Path
from time import strftime
from os.path import expandvars
from colorama import Fore, Back, Style

class Singleton(type):
    '''Make sure there is a single instance of the logger class at any time.'''
    _instances = {}
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(
                Singleton, cls).__call__(*args, **kwargs)
        return cls._instances[cls]
    
       
# https://gist.github.com/joshbode/58fac7ababc700f51e2a9ecdebe563ad
class ColoredFormatter(logging.Formatter):

    def __init__(self, *args, colors=None, **kwargs):
        """Initialize the formatter with specified format strings."""

        super().__init__(*args, **kwargs)

        self.colors = colors if colors else {}

    def format(self, record) -> str:
        """Format the specified record as text."""

        record.color = self.colors.get(record.levelname, '')
        record.reset = Style.RESET_ALL if self.colors else ''

        return super().format(record)


class ConsoleFormatter(ColoredFormatter):
    '''Short console format: INFO messages as they are, other levels with a (colored) tag.'''

    def format(self, record) -> str:
        msg = record.getMessage()
        if record.exc_info:
            msg += '\n' + self.formatException(record.exc_info)
        if record.levelno == logging.INFO:
            return msg
        color = self.colors.get(record.levelname, '')
        reset = Style.RESET_ALL if color else ''
        return f'{color}{record.levelname}{reset}: {msg}'




class GsfLogger(metaclass=Singleton):
    '''This class defines the logging format, level and output.'''

    def __init__(self):
        # Log files: full records, without colors.
        self.formatter = ColoredFormatter(
            '{asctime} | {levelname:8} | {name} | {message} | ({filename}:{lineno})',
            style='{', datefmt='%Y-%m-%d %H:%M:%S',
        )
        # Console: short messages; colors only on a terminal.
        colors = {
            'DEBUG': Fore.CYAN,
            'WARNING': Fore.YELLOW,
            'ERROR': Fore.RED,
            'CRITICAL': Fore.RED + Back.WHITE + Style.BRIGHT,
        } if sys.stdout.isatty() else {}
        self.console_formatter = ConsoleFormatter(colors=colors)
        self.logLevel = None
        self.rootLogsDir = None
        self.today = strftime('%Y%m%d')
        self.now = strftime('%H%M%S')

    @staticmethod
    def mapLogLevel(verboseLvl):
        if verboseLvl == 0:
            return logging.WARNING
        elif verboseLvl == 1:
            return logging.INFO
        elif verboseLvl is not None and verboseLvl >= 2:
            return logging.DEBUG
        else:
            raise ValueError(f"Invalid value for verboseLvl ({verboseLvl}). Allowed values are 0 (WARNING), 1 (INFO), 2 or more (DEBUG)")


    def setLogger(self, rootPath=None, logLevel=1):
        """
        Must be called once, before getLogger()
        It sets the root directory of the logs, the log level and the formatter. 
        It defines a common stream handler for all the loggers. (TODO: think about it in a multiprocessing/multithread context)
        """
        if rootPath is not None:
            # Relative to rootPath (an absolute path here would make joinpath ignore rootPath).
            self.rootLogsDir = Path(expandvars(rootPath)).joinpath("logs")
            self.rootLogsDir.mkdir(parents=True, exist_ok=True)
        
        self.logLevel = GsfLogger.mapLogLevel(logLevel)
        
        self.sh = logging.StreamHandler(sys.stdout)
        self.sh.setLevel(self.logLevel)
        self.sh.setFormatter(self.console_formatter)
        return self

    def getRootLogsDir(self):
        return self.rootLogsDir

    def getLogger(self, loggerName, id=None, addFileHandler=True):
        """
        We expect the loggerName to have the following format: <class_name>_<id>
        """
        if id is not None:
            logger = logging.getLogger(f"{loggerName}.{id}")
        else:
            logger = logging.getLogger(loggerName)

        logger.setLevel(self.logLevel)

        # avoid duplicating handlers   
        # One console handler: the current one (its level may have changed since the last setLogger()).
        for h in list(logger.handlers):
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) and h is not self.sh:
                logger.removeHandler(h)
        if self.sh not in logger.handlers:
            logger.addHandler(self.sh)

        # We want each class to log in its own file.
        # We don't want to propagate the log events to the ancestors of the logger.
        logger.propagate = False


        if addFileHandler:

            if not self.rootLogsDir.exists():
                raise Exception(f"Log output directory {self.rootLogsDir} does not exist. Call setLogger() first.")

            if id is not None:
                loggerName += f"_{id}"

            loggerOutputDir = str(self.rootLogsDir.joinpath(loggerName+".log"))

            # Avoid duplicating handlers: a logger that already writes to this file
            # (e.g. when several Mainbody objects are made in one process) gets no new one.
            fh_exist = [h for h in logger.handlers if isinstance(h, logging.FileHandler)
                        and h.baseFilename == os.path.abspath(loggerOutputDir)]
            if fh_exist:
                for fh in fh_exist:
                    fh.setLevel(self.logLevel)
            else:
                fh = logging.FileHandler(loggerOutputDir)
                fh.setLevel(self.logLevel)
                fh.setFormatter(self.formatter)
                logger.addHandler(fh)

        # Messages from other gsf modules (logging.getLogger('gsf.<module>')) go to the same handlers.
        if logger.name.startswith('gsf.'):
            self._share_handlers(logger)

        return logger

    def _share_handlers(self, logger):
        '''Attach `logger`'s handlers to the parent `gsf` logger (once).'''
        parent = logging.getLogger('gsf')
        parent.setLevel(self.logLevel)
        parent.propagate = False
        for h in logger.handlers:
            if h in parent.handlers:
                continue
            # Replace, rather than stack, handlers of the same kind/target (e.g. several fits in one session).
            for old in list(parent.handlers):
                same_file = isinstance(h, logging.FileHandler) and isinstance(old, logging.FileHandler) \
                    and old.baseFilename == h.baseFilename
                same_console = not isinstance(h, logging.FileHandler) and not isinstance(old, logging.FileHandler)
                if same_file or same_console:
                    parent.removeHandler(old)
            parent.addHandler(h)
    
    @staticmethod
    def getDefaultLogger(loggerName, logLevel):
        return GsfLogger() \
                        .setLogger(rootPath=None, logLevel=logLevel) \
                        .getLogger(loggerName, addFileHandler=False)