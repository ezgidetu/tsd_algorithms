def __get_version():
    import os.path
    version_filename = os.path.join(os.path.dirname(__file__), 'VERSION')
    with open(version_filename) as version_file:
        version = version_file.read().strip()
    return version


__version__ = __get_version()

import tomosipo.torch_support

from .mirt import mirt

# imwip is an optional warping backend; keep it out of the import path of every
# other algorithm, and fail with a useful message only if mirt_imwip is called.
try:
    from .mirt_imwip import mirt_imwip
except ImportError as error:
    _imwip_error = error   # the `as` name is deleted at the end of the block

    def mirt_imwip(*args, **kwargs):
        raise ImportError(
            "mirt_imwip requires the optional 'imwip' package "
            "(pip install tsd_algorithms[imwip])"
        ) from _imwip_error

from .tddip import tddip
from .tddip_naive import tddip_naive
from .dds import dds
