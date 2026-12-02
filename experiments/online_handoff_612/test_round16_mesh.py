import ctypes as ct,tempfile,unittest
from pathlib import Path
import numpy as np
from round16_mesh_oracle import native

class FrontFaceDepth(unittest.TestCase):
 def test_front_face_clip_and_backface(self):
  # Winding normal -z faces an optical +z ray. The ordinary visual is one-sided.
  text='solid plate\nfacet normal 0 0 -1\nouter loop\nvertex -1 -1 .1\nvertex 0 1 .1\nvertex 1 -1 .1\nendloop\nendfacet\nendsolid plate\n'
  lib=native()
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'plate.stl';path.write_text(text);h=lib.mesh_load(str(path).encode(),np.ones(3))
   self.assertTrue(h)
   try:
    T=np.ascontiguousarray(np.eye(4)[:3]);pixel=np.zeros((1,2));out=np.empty(1)
    lib.mesh_cast(h,T,pixel,1,.02,.75,out);self.assertAlmostEqual(out[0],.1,places=7)
    lib.mesh_cast(h,T,pixel,1,.15,.75,out);self.assertTrue(np.isinf(out[0]))
    T[2,2]=-1;T[2,3]=.2;lib.mesh_cast(h,T,pixel,1,.02,.75,out);self.assertTrue(np.isinf(out[0]))
    A=np.eye(4);B=np.eye(4);B[2,3]=.1
    self.assertAlmostEqual(lib.mesh_distance(h,A,h,B),.1,places=7)
   finally:lib.mesh_free(h)

if __name__=='__main__':unittest.main()
