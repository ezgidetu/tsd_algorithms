def __get_version():
    import os.path
    version_filename = os.path.join(os.path.dirname(__file__), 'VERSION')
    with open(version_filename) as version_file:
        version = version_file.read().strip()
    return version


__version__ = __get_version()

import tomosipo.torch_support

from .mirt import mirt
from .mirt_imwip import mirt_imwip
from .tddip import tddip
from .tddip_naive import tddip_naive
from .dds import dds
