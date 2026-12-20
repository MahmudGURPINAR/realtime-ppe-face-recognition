import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if "ultralytics" not in sys.modules:
    ultralytics_stub = types.ModuleType("ultralytics")
    ultralytics_stub.YOLO = object
    sys.modules["ultralytics"] = ultralytics_stub

if "deepface" not in sys.modules:
    deepface_stub = types.ModuleType("deepface")
    deepface_stub.DeepFace = object
    sys.modules["deepface"] = deepface_stub
