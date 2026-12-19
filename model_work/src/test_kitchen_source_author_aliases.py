"""Protect reserved source authors despite display-name aliases or missing attribution."""
import unittest
from screen_kitchen_source_author_aliases import author_keys,author_status


class AuthorAliasTests(unittest.TestCase):
    def test_profile_link_survives_display_aliases(self):
        left=author_keys('<a href="/wiki/User:Example_User">Example</a>')
        right=author_keys('<a href="https://commons.wikimedia.org/wiki/User:Example_User">Example of New Orleans</a>')
        self.assertTrue(left & right)
        self.assertEqual(author_status(right,left,set()),'held_related_protected_author')

    def test_flickr_people_and_photos_share_owner_identity(self):
        a=author_keys('<a href="https://www.flickr.com/people/12345@N00/">A</a>')
        b=author_keys('<a href="https://www.flickr.com/photos/12345@N00/987654/">Different display</a>')
        self.assertTrue(a & b)
        self.assertEqual(author_status(b,set(),a),'related_known_author_pending_scene_review')

    def test_missing_and_placeholder_authors_are_held(self):
        for raw in ('','unknown','Own work'):
            self.assertEqual(author_status(author_keys(raw),set(),set()),'held_attribution_manual_review')

    def test_unrelated_domain_does_not_create_wikimedia_identity(self):
        a=author_keys('<a href="https://example.invalid/wiki/User:Example_User">Different person</a>')
        self.assertNotIn('wikimedia-user:example user',a)
        self.assertEqual(author_status(a,{'wikimedia-user:example user'},set()),'unmatched_author_metadata_pending_visual_review')


if __name__=='__main__':unittest.main()
