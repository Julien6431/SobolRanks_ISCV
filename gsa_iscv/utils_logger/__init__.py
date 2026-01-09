from .pylogger import get_pylogger, set_project_root
import logging

get_pylogger("numexpr").setLevel(logging.WARNING)
