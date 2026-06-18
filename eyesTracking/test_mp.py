import sys
import os
import mediapipe
base = os.path.dirname(mediapipe.__file__)
solutions_path = os.path.join(base, 'python', 'solutions')
sys.path.append(solutions_path)
try:
    import face_mesh
    print("FaceMesh imported successfully via path hack")
    print("SUCCESS")
except Exception as e:
    print("FAILED:", e)
