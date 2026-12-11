"""
Protease cleavage sites for fusion linkers.

A zymogen is only useful if the binder can be taken off again, so the linker
built by ``fuse`` almost always has to carry a protease site. This module holds
the curated site table (``data/proteases.yaml``) and the three questions that
actually come up when choosing one:

**What is left behind?** Cleavage splits the site itself. The P-side stays on
the upstream segment, the P'-side starts the downstream one. The P'-side is the
part that matters: it sits in front of the downstream domain, so if that domain
is the catalytic one, those residues are extra N-terminal residues on an enzyme
that was designed without them.

**Can it be scarless?** Not every P'-side has to be added. TEV needs one residue
at P1' and tolerates most of them, so a downstream domain that natively starts
with Met already satisfies the site: put ``ENLYFQ`` at the end of the linker and
the construct cleaves to a native N-terminus. ``cleavage_outcome`` works this
out from the sequence rather than leaving it to be reasoned out by hand, and it
is orientation-dependent -- the same design fused the other way round usually
cannot do it.

**Does the site occur anywhere else?** A site that also appears inside the
target or the binder cuts the construct somewhere unintended. ``scan_offtarget``
checks the whole construct, not just the linker.

Sites are described in Schechter-Berger notation with the scissile bond marked:

    ENLYFQ|S        P6..P1 | P1'
    LEVLFQ|GP       P6..P1 | P1' P2'

Only sites that are a short linear motif can go in a linker at all. Some
widely-used proteases (SUMO/Ulp1, IdeS) read a folded domain instead, and are
carried in the table with ``linear: false`` so they can be reported but are
refused by the linker designer.
"""

import re
from pathlib import Path

DATA_FILE = Path(__file__).resolve().parent / "data" / "proteases.yaml"

# Spacer alphabet for composed linkers. GS repeats are the default flexible
# spacer in the literature and are what DEFAULT_LINKER already used.
SPACER_UNIT = "GGGS"

# One-letter codes, for validating a hand-written site.
AA1 = set("ACDEFGHIKLMNPQRSTVWY")


class Protease(object):
    """
    One row of the site table.

    The site is stored split at the scissile bond: ``p_side`` ends the upstream
    fragment, ``p_prime_side`` starts the downstream one. ``p_prime_allowed``
    gives, per P' position, the residues that still support cleavage -- it is
    what makes a scarless junction detectable.
    """

    def __init__(self, name, data):
        self.name = name
        self.full_name = data.get("full_name", name)
        self.aliases = [a.lower() for a in data.get("aliases", [])]
        self.category = data.get("category", "laboratory")
        self.linear = bool(data.get("linear", True))
        self.site = data.get("site", "")
        self.p_side, self.p_prime_side = split_site(self.site) if self.site else ("", "")
        self.p_prime_allowed = [set(s) for s in data.get("p_prime_allowed", [])]
        # residues that BLOCK cleavage at P1' even though the site itself needs
        # nothing there. Factor Xa and enterokinase cut straight after their
        # recognition sequence -- scarless by construction -- but not if the
        # next residue is one of these.
        self.p_prime_excluded = set(data.get("p_prime_excluded", ""))
        self.regex = data.get("regex") or None
        # a deliberately looser pattern for off-target scanning, where missing
        # a real site costs more than reporting a doubtful one
        self.regex_scan = data.get("regex_scan") or None
        self.notes = data.get("notes", "")
        self.reference = data.get("reference", "")
        self.confidence = data.get("confidence", "")

    def __repr__(self):
        return "<Protease {} {}>".format(self.name, self.site or "(no linear site)")

    def allowed_at(self, index):
        """
        Residues accepted at P(index+1)'. Falls back to the literal residue of
        the site when the table does not list alternatives, which is the
        conservative reading: only the canonical residue is assumed to work.
        """
        if index < len(self.p_prime_allowed):
            return self.p_prime_allowed[index]
        if index < len(self.p_prime_side):
            return {self.p_prime_side[index]}
        return set()

    def pattern(self, scan=False):
        """
        Compiled regex used to find the site in a sequence. With ``scan`` the
        looser off-target pattern is preferred where the table gives one.
        Without any regex the literal site is used, scissile bond removed.
        """
        if scan and self.regex_scan:
            return re.compile(self.regex_scan)
        return re.compile(self.regex if self.regex else self.site.replace("|", ""))

    def blocked_by(self, downstream_seq):
        """
        The residue that would stop this protease cutting at the junction, or
        None. Only the P1' exclusions are checked: the positive requirements
        are handled by the linker composition.
        """
        if not downstream_seq or not self.p_prime_excluded:
            return None
        # the residue landing at P1' is the first one the site does not supply
        index = len(self.p_prime_side)
        if index >= len(downstream_seq):
            return None
        residue = downstream_seq[index] if self.p_prime_side else downstream_seq[0]
        return residue if residue in self.p_prime_excluded else None


def split_site(site):
    """
    Split ``ENLYFQ|S`` into ("ENLYFQ", "S"). A site without a marked scissile
    bond is taken to be entirely on the P-side, which is how an exopeptidase or
    a domain-recognising enzyme ends up in the table.
    """
    if "|" not in site:
        return site, ""
    p_side, p_prime_side = site.split("|", 1)
    return p_side, p_prime_side


def load_proteases(path=None):
    """
    Read the site table. ``path`` overrides the shipped file, so a site that is
    not in the table can be used without editing the package.
    """
    import yaml
    path = Path(path) if path else DATA_FILE
    with open(path) as handle:
        data = yaml.safe_load(handle) or {}
    entries = data.get("proteases", [])
    table = {}
    for entry in entries:
        name = entry.get("name")
        if not name:
            continue
        table[name] = Protease(name, entry)
    return table


def find_protease(query, table=None):
    """
    Look a protease up by name or alias, case-insensitively, then by substring.
    Raises KeyError listing the near misses, because a silently wrong site is
    far worse than a failed lookup.
    """
    table = table if table is not None else load_proteases()
    wanted = query.strip().lower()
    for name, protease in table.items():
        if wanted == name.lower() or wanted in protease.aliases:
            return protease
    partial = [p for name, p in table.items()
               if wanted in name.lower() or wanted in p.full_name.lower()]
    if len(partial) == 1:
        return partial[0]
    if partial:
        raise KeyError("{!r} is ambiguous: {}".format(
            query, ", ".join(sorted(p.name for p in partial))))
    raise KeyError("no protease matching {!r}. Known: {}".format(
        query, ", ".join(sorted(table))))


def search_proteases(query, table=None):
    """
    Free-text search over name, full name, aliases, site and notes. Used by the
    ``protease search`` command, where returning several hits is the point.
    """
    table = table if table is not None else load_proteases()
    wanted = query.strip().lower()
    hits = []
    for name, protease in sorted(table.items()):
        haystack = " ".join([name, protease.full_name, protease.site,
                             protease.notes, " ".join(protease.aliases)]).lower()
        if wanted in haystack:
            hits.append(protease)
    return hits


# --------------------------------------------------------------------------
# scar accounting
# --------------------------------------------------------------------------

def scarless_prefix(protease, downstream_seq):
    """
    How many leading residues of ``downstream_seq`` already satisfy the P'-side
    of the site. This is the whole scarless story: that many P' residues do not
    have to be added to the construct, because the domain supplies them itself.

    Returns an int from 0 to len(p_prime_side).
    """
    matched = 0
    for index in range(len(protease.p_prime_side)):
        if index >= len(downstream_seq):
            break
        if downstream_seq[index] in protease.allowed_at(index):
            matched += 1
        else:
            break
    return matched


def cleavage_outcome(protease, linker, upstream_seq, downstream_seq):
    """
    What the two fragments look like after the protease has run.

    Returns a dict with the post-cleavage N-terminus of the downstream fragment
    and the number of non-native residues on each side. ``scar_downstream`` is
    the number that counts for a zymogen whose catalytic domain sits downstream.
    """
    site_in_linker = protease.site.replace("|", "")
    full = upstream_seq + linker + downstream_seq
    linker_start = len(upstream_seq)
    linker_end = linker_start + len(linker)
    # The site that matters is the one in the linker. Taking the first match in
    # the construct would mistake an off-target occurrence in the upstream
    # domain for the intended junction and report the wrong scar, so prefer a
    # match that starts inside the linker and only fall back to the first one
    # anywhere if the linker carries no site at all.
    matches = list(protease.pattern().finditer(full))
    match = next((m for m in matches if linker_start <= m.start() < linker_end),
                 matches[0] if matches else None)
    outcome = {"cleaves": bool(match), "site": site_in_linker,
               "scar_upstream": None, "scar_downstream": None,
               "downstream_nterm": None, "upstream_cterm": None,
               "span": None}
    if not match:
        return outcome
    # span of the site that is actually used, so an off-target scan of the same
    # construct can leave this one occurrence out and report only the rest
    outcome["span"] = (match.start(), match.end())
    # cut after the P-side of the matched occurrence
    cut = match.start() + len(protease.p_side)
    upstream_fragment = full[:cut]
    downstream_fragment = full[cut:]
    outcome["upstream_cterm"] = upstream_fragment[-12:]
    outcome["downstream_nterm"] = downstream_fragment[:12]
    # residues of the construct that are neither upstream nor downstream domain,
    # i.e. linker-derived, and therefore left behind on each fragment
    outcome["scar_upstream"] = max(0, min(cut, linker_end) - linker_start)
    outcome["scar_downstream"] = max(0, linker_end - max(cut, linker_start))
    return outcome


# --------------------------------------------------------------------------
# linker composition
# --------------------------------------------------------------------------

def spacer(length):
    """
    A flexible spacer of exactly ``length`` residues, cut from repeated GGGS.
    """
    if length <= 0:
        return ""
    repeats = (length // len(SPACER_UNIT)) + 1
    return (SPACER_UNIT * repeats)[:length]


def design_linker(protease, total_length, downstream_seq="", scarless=True):
    """
    Compose a linker of ``total_length`` residues carrying the site.

    The site is placed at the C-terminal end of the linker so that its P'-side
    falls on the downstream domain wherever the domain's own first residues are
    accepted there. That is what makes a scarless junction possible, and it is
    why this takes the downstream sequence rather than just a length.

    Returns (linker, info).
    """
    if not protease.linear:
        raise ValueError(
            "{} does not recognise a short linear motif ({}); it cannot be "
            "encoded in a linker.".format(protease.name, protease.notes or "needs a folded domain"))
    free = scarless_prefix(protease, downstream_seq) if scarless else 0
    # P' residues the construct has to supply itself
    added_prime = protease.p_prime_side[free:]
    site_residues = protease.p_side + added_prime
    if len(site_residues) > total_length:
        raise ValueError(
            "{} needs {} residues ({}) but the linker is {}".format(
                protease.name, len(site_residues), site_residues, total_length))
    pad = total_length - len(site_residues)
    linker = spacer(pad) + site_residues
    info = {"protease": protease.name, "site": protease.site,
            "scarless_prefix": free, "added_p_prime": added_prime,
            "spacer": spacer(pad), "length": len(linker),
            "blocked_by": protease.blocked_by(downstream_seq)}
    return linker, info


def scan_offtarget(sequence, table=None, proteases=None, exclude_span=None):
    """
    Find occurrences of each site in a sequence. ``exclude_span`` is a
    (start, end) half-open range to ignore -- the linker's own intended site,
    so that only genuinely unintended hits are reported.

    Returns a list of (protease_name, position, matched_text), 0-based.
    """
    if proteases is not None:
        chosen = proteases
    else:
        chosen = list((table if table is not None else load_proteases()).values())
    hits = []
    for protease in chosen:
        if not protease.site:
            continue
        for match in protease.pattern(scan=True).finditer(sequence):
            if exclude_span and not (match.end() <= exclude_span[0]
                                     or match.start() >= exclude_span[1]):
                continue
            hits.append((protease.name, match.start(), match.group(0)))
    return sorted(hits, key=lambda hit: (hit[1], hit[0]))
