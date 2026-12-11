"""
Tests for the protease site table and the scar accounting built on it.

These need nothing but pyyaml, so they run in a cluster install too:

    python -m pytest tests/test_proteases.py
"""

import pytest

from zymotools.proteases import (cleavage_outcome, design_linker,
                                 find_protease, load_proteases, scan_offtarget,
                                 scarless_prefix, spacer, split_site)

# a domain that natively starts with Met, and one that starts with a residue
# TEV will not accept at P1'
MET_DOMAIN = "MSKVLIVGAGPAGL"
ASP_DOMAIN = "DKLEEALRKAWYH"


@pytest.fixture(scope="module")
def table():
    return load_proteases()


@pytest.fixture(scope="module")
def tev(table):
    return find_protease("TEV", table)


def test_split_site():
    assert split_site("ENLYFQ|S") == ("ENLYFQ", "S")
    assert split_site("LEVLFQ|GP") == ("LEVLFQ", "GP")
    # no marked bond: everything counts as the P side
    assert split_site("DDDDK") == ("DDDDK", "")


def test_spacer_is_exact_length():
    for n in range(0, 20):
        assert len(spacer(n)) == n
    assert set(spacer(12)) <= set("GS")


def test_table_entries_are_well_formed(table):
    assert table, "the shipped table is empty"
    for protease in table.values():
        if not protease.linear:
            continue
        assert protease.site, "{} is linear but has no site".format(protease.name)
        assert "|" in protease.site, "{} has no marked scissile bond".format(protease.name)
        # a P' position may not claim residues outside the alphabet
        for index in range(len(protease.p_prime_side)):
            assert protease.allowed_at(index) <= set("ACDEFGHIKLMNPQRSTVWY")
        # a site goes into a gene, so it may only contain real amino acids:
        # a consensus placeholder like the X of RXKR would be built literally
        assert set(protease.site.replace("|", "")) <= set("ACDEFGHIKLMNPQRSTVWY"), \
            "{} site has a non-amino-acid character".format(protease.name)
        # the regex has to match the site it describes
        assert protease.pattern().search(protease.site.replace("|", "")), \
            "{} regex does not match its own site".format(protease.name)


def test_lookup_by_alias_and_failure(table):
    assert find_protease("tev", table).name == "TEV"
    with pytest.raises(KeyError):
        find_protease("not-a-protease", table)


def test_met_satisfies_tev_p1_prime(tev):
    # the whole point: a native Met means no residue has to be added
    assert scarless_prefix(tev, MET_DOMAIN) == 1
    assert scarless_prefix(tev, ASP_DOMAIN) == 0


def test_designed_linker_is_scarless_for_met(tev):
    linker, info = design_linker(tev, 15, downstream_seq=MET_DOMAIN)
    assert len(linker) == 15
    assert linker.endswith("ENLYFQ")      # site at the very end, P1' is the Met
    assert info["added_p_prime"] == ""
    outcome = cleavage_outcome(tev, linker, "AAAA", MET_DOMAIN)
    assert outcome["cleaves"]
    assert outcome["scar_downstream"] == 0
    assert outcome["downstream_nterm"].startswith("MSKV")


def test_designed_linker_adds_p_prime_when_needed(tev):
    linker, info = design_linker(tev, 15, downstream_seq=ASP_DOMAIN)
    assert info["added_p_prime"] == "S"
    # this is the linker the tool shipped as its default, which is the right
    # answer for a domain that cannot supply P' itself
    assert linker == "GGGSGGGSENLYFQS"
    outcome = cleavage_outcome(tev, linker, "AAAA", ASP_DOMAIN)
    assert outcome["scar_downstream"] == 1
    assert outcome["downstream_nterm"].startswith("SDKL")


def test_linker_too_short_is_refused(tev):
    with pytest.raises(ValueError):
        design_linker(tev, 4, downstream_seq=MET_DOMAIN)


def test_non_linear_site_is_refused(table):
    domain_readers = [p for p in table.values() if not p.linear]
    if not domain_readers:
        pytest.skip("no domain-recognising entry in the table")
    with pytest.raises(ValueError):
        design_linker(domain_readers[0], 15, downstream_seq=MET_DOMAIN)


def test_upstream_offtarget_does_not_hijack_the_junction(tev):
    """
    A site inside the upstream domain must not be mistaken for the junction:
    the scar reported has to describe the linker's own site.
    """
    upstream = "AAENLYFQSAAA"           # an off-target site, before the linker
    linker, _ = design_linker(tev, 15, downstream_seq=MET_DOMAIN)
    outcome = cleavage_outcome(tev, linker, upstream, MET_DOMAIN)
    assert outcome["scar_downstream"] == 0
    assert outcome["downstream_nterm"].startswith("MSKV")
    # and the earlier copy is still reported as off-target
    construct = upstream + linker + MET_DOMAIN
    assert len(scan_offtarget(construct, proteases=[tev],
                              exclude_span=outcome["span"])) == 1


def test_offtarget_scan_finds_and_excludes(tev):
    upstream, downstream = "AAAA", MET_DOMAIN
    linker, _ = design_linker(tev, 15, downstream_seq=downstream)
    construct = upstream + linker + downstream
    outcome = cleavage_outcome(tev, linker, upstream, downstream)
    # the intended site is the only one in this construct
    assert scan_offtarget(construct, proteases=[tev],
                          exclude_span=outcome["span"]) == []
    # put a second copy inside the downstream domain and it must be reported
    dirty = upstream + linker + "MSKVENLYFQSGGAPWL"
    outcome = cleavage_outcome(tev, linker, upstream, "MSKVENLYFQSGGAPWL")
    hits = scan_offtarget(dirty, proteases=[tev], exclude_span=outcome["span"])
    assert len(hits) == 1
