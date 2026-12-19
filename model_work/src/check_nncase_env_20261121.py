import sys
import nncase
print("python", sys.version)
print("nncase", getattr(nncase, "__version__", "unknown"))
print("nncase module", nncase.__file__)
