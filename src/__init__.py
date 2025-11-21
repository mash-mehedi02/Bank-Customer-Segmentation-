"""
Customer Segmentation package.

This package contains modules for data preprocessing, clustering, visualization, 
utilities, interpretation, and configuration.
"""

from . import config
from . import preprocessing
from . import clustering
from . import visualization
from . import utils
from . import interpretation

__all__ = [
    'config',
    'preprocessing',
    'clustering',
    'visualization',
    'utils',
    'interpretation'
]

