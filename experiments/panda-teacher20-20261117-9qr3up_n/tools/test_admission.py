import copy,unittest
from admission import validate_membership

class AdmissionTests(unittest.TestCase):
    def rows(self):
        return [dict(seed=i,layout_id='layout-'+str(i),passed=True,full=True,teacher=True,timing=True,source=True) for i in range(20)]
    def test_complete_distinct_expected_set(self):
        self.assertTrue(validate_membership(self.rows(),set(range(20))))
    def test_missing_or_extra_episode_fails(self):
        for rows in (self.rows()[:-1],self.rows()+[self.rows()[0]]):
            with self.assertRaises(ValueError):validate_membership(rows,set(range(20)))
    def test_duplicate_geometry_different_seed_fails(self):
        rows=self.rows();rows[-1]['layout_id']=rows[0]['layout_id']
        with self.assertRaises(ValueError):validate_membership(rows,set(range(20)))
    def test_failed_or_mixed_origin_or_unverified_episode_fails(self):
        for key in ('passed','full','teacher','timing','source'):
            rows=self.rows();rows[2][key]=False
            with self.subTest(key=key),self.assertRaises(ValueError):validate_membership(rows,set(range(20)))
    def test_heldout_or_unexpected_seed_fails(self):
        rows=self.rows();rows[0]['seed']=11003
        with self.assertRaises(ValueError):validate_membership(rows,set(range(20)))

if __name__=='__main__':unittest.main()
