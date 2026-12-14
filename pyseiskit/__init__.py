# Multiple-export modules
from .modules import gain
from .modules import sourceData
from .modules import clip
from .modules import fk
from .modules import velocityModel
from .modules import stack
from .modules import mute
from .modules.math import customMath

# Single-export modules/items exposed directly at the root
from .modules.palettes.PALETTES import PALETTES

from .modules.applyGains.applyGains import applyGains
from .modules.applyGains.contracts.GainsDictType import GainsDictType, GainKeyType

from .modules.normalization import normalizeTraces
