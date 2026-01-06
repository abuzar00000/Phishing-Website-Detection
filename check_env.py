import sys
import pkgutil
print('executable:', sys.executable)
print('version:', sys.version)
print('cwd:', sys.path[0])
print('\n--- sys.path ---')
for p in sys.path:
    print(p)
print('\n--- pandas spec ---')
print(pkgutil.find_loader('pandas'))
print('\n--- modules available (sample) ---')
print([m for m in list(sys.modules.keys()) if 'pandas' in m or 'importlib' in m or 'pip' in m])
try:
    import pandas as pd
    print('pandas OK, version:', pd.__version__)
except Exception as e:
    print('pandas import error:', type(e), e)
try:
    import importlib
    print('importlib has util:', hasattr(importlib, 'util'))
except Exception as e:
    print('importlib import error:', type(e), e)
