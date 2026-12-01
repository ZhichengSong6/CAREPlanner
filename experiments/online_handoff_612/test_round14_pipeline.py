import hashlib,re,unittest
from pathlib import Path


class PassiveFusion(unittest.TestCase):
    def test_removing_recording_recovers_exact_previous_fusion(self):
        p=Path(__file__).resolve().parents[2]/'src/care_confidence_map/src/tof_fusion_self_filter_node.cpp'
        original=re.sub(r'^[ \t]*// CARE_PIPELINE_READONLY_BEGIN\n.*?^[ \t]*// CARE_PIPELINE_READONLY_END\n','',p.read_text(),flags=re.M|re.S)
        self.assertEqual(hashlib.sha256(original.encode()).hexdigest(),'68c198ab11896c6a9003a23c65e4fa4e56af84851ca1acc84409ff2e37066ebd')


if __name__=='__main__':unittest.main()
