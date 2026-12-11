"""
Tests for the linker viewer's cleavage-site panel.

Only the composition logic is covered: it is deliberately kept out of the
reactive so it can be tested without a browser. Skipped where Shiny is not
installed, which is the normal case on a cluster.
"""

import pytest

pytest.importorskip("shiny", reason="viewer tests need the viewer extra")

from zymotools.apps.linker_viewer import (PROTEASE_CHOICES, describe_linker,  # noqa: E402
                                          usable_chains)
from zymotools.proteases import find_protease  # noqa: E402

UPSTREAM = "AAAAKR"
MET_DOMAIN = "MSKVLIVGAGPAGL"
ASP_DOMAIN = "DKLEEALRKA"


def test_only_linear_sites_are_offered():
    # the first entry is the empty "(none)" choice
    assert PROTEASE_CHOICES[""] == "(none)"
    assert "SUMO" not in PROTEASE_CHOICES, \
        "SUMO reads a folded domain and cannot be put in a linker"
    assert "TEV" in PROTEASE_CHOICES


def test_met_downstream_reports_no_scar():
    text = describe_linker(find_protease("TEV"), 15, UPSTREAM, MET_DOMAIN)
    assert "GGGSGGGSGENLYFQ" in text
    assert "Scar:           none" in text
    assert "supplies P'" in text


def test_other_downstream_reports_the_added_residue():
    text = describe_linker(find_protease("TEV"), 15, UPSTREAM, ASP_DOMAIN)
    assert "GGGSGGGSENLYFQS" in text
    assert "1 residue(s) (S)" in text


def test_blocking_residue_is_warned_about():
    # factor Xa adds nothing downstream, but Pro at P1' stops it cutting
    text = describe_linker(find_protease("factor-Xa"), 15, UPSTREAM, "PKLEEALRKA")
    assert "adds nothing downstream" in text
    assert "blocks cleavage" in text


def test_offtarget_site_upstream_is_warned_about():
    text = describe_linker(find_protease("TEV"), 15, "AAENLYFQSAA", MET_DOMAIN)
    assert "also occurs at" in text
    # and the junction itself is still read correctly despite the earlier copy
    assert "Scar:           none" in text


def test_site_too_long_for_the_linker_explains_itself():
    text = describe_linker(find_protease("TEV"), 5, UPSTREAM, MET_DOMAIN)
    assert "needs 6 residues" in text


def test_over_cap_junction_is_still_described():
    """
    A junction too long for pyDisgro still gets its scar analysis: the warning
    leads, but refusing to say anything made the panel look broken.
    """
    text = describe_linker(find_protease("TEV"), 21, UPSTREAM, MET_DOMAIN)
    assert text.startswith("WARNING:")
    assert "over the 18 residue pyDisgro limit" in text
    assert "Linker (21 aa)" in text
    assert "Scar:           none" in text


def test_usable_chains_falls_back_when_chain_a_is_absent():
    """
    The selects start on "A". 1TGS is chains Z and I, and pointing the
    selection at an absent chain used to kill the upload effect outright.
    """
    assert usable_chains(["I", "Z"], "A", "A") == ("I", "Z")
    # an existing selection is respected
    assert usable_chains(["I", "Z"], "Z", "I") == ("Z", "I")
    # one valid, one not
    assert usable_chains(["I", "Z"], "Z", "A") == ("Z", "Z")
    # single-chain and empty structures do not raise
    assert usable_chains(["B"], "A", "A") == ("B", "B")
    assert usable_chains([], "A", "A") == (None, None)
