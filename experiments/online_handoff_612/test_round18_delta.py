import hashlib,tempfile,unittest
from pathlib import Path
import numpy as np
from round18_delta_maps import encode
from round18_snapshots import blob

class LosslessRawMaps(unittest.TestCase):
 def test_float_bits_length_changes_and_keyframes(self):
  a=np.ones(4096,np.float32);frames=[]
  for i in range(40):
   a[i]=np.nextafter(a[i],np.float32(2));frames.append(a.tobytes())
  frames.insert(19,b'changed frame layout');frames.append(frames[0])
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'map.dblocks';offsets=encode(frames,p)
   for frame,offset in zip(frames,offsets):self.assertEqual(blob(str(p),offset,hashlib.sha256(frame).hexdigest()),frame)
   with self.assertRaises(ValueError):blob(str(p),offsets[-1],'0'*64)
   blob.cache_clear()

if __name__=='__main__':unittest.main()
