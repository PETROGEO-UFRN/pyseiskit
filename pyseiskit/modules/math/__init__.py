from types import SimpleNamespace

from .pow import pow
from .exp import exp

# *** exported as one name: customMath.pow, customMath.exp (not to be confused with Python's math)
customMath = SimpleNamespace(pow=pow, exp=exp)
