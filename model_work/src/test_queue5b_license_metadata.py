import unittest
from queue5b_license_metadata import license_allowed

class CC0MetadataTests(unittest.TestCase):
    def test_documented_cc0_deed_and_canonical_urls(self):
        for url in ('http://creativecommons.org/publicdomain/zero/1.0/deed.en','https://creativecommons.org/publicdomain/zero/1.0/'):
            self.assertTrue(license_allowed('CC0',url))
    def test_other_domain_path_or_license_not_inferred(self):
        for name,url in [('Public domain',''),('CC0','https://creativecommons.org.evil.invalid/publicdomain/zero/1.0/'),('CC BY-SA 4.0','http://creativecommons.org/publicdomain/zero/1.0/deed.en'),('CC0','http://creativecommons.org:81/publicdomain/zero/1.0/')]:
            self.assertFalse(license_allowed(name,url))
if __name__=='__main__':unittest.main()
