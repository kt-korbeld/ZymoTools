"""
Shiny app for interactively estimating fusion-linker length.
Upload a PDB, pick a start and end residue (typically the two chain termini to
be fused), and the app traces the shortest solvent path around the protein and
reports the minimum linker length in residues.

Picking a protease as well turns that number into a sequence. The End Path
selection is what decides this: it is the start of the downstream segment, so
it is what the P' side of a cleavage site lands on. Change it and the scar
changes with it, which is easier to see here than to work out by hand.
"""

import base64

import MDAnalysis
from shiny import App, ui, reactive, render

from ..fuse import MAX_LINKER
from ..linker import shortest_linker_path, residues_for_length
from ..proteases import (cleavage_outcome, design_linker, load_proteases,
                         scan_offtarget)
# the upload is restricted to .pdb, and Shiny's temp datapath does not reliably
# keep that suffix, so parse as PDB rather than letting load_atom_records guess
from ..structure import read_pdb_records, records_to_sequence

# only sites that can actually be put in a linker are offered
PROTEASES = {name: p for name, p in load_proteases().items() if p.linear and p.site}
PROTEASE_CHOICES = dict([("", "(none)")]
                        + [(name, "{}  {}".format(name, p.site))
                           for name, p in sorted(PROTEASES.items())])


def usable_chains(chainids, current_1, current_2):
    """
    Keep each chain selection if the uploaded structure has it, else fall back
    to the first and last chain -- for a two-chain complex, one of each.

    The selects start on a hardcoded "A", so a structure whose chains are named
    anything else (1TGS is Z and I) left the selection pointing at a chain that
    is not there. Selecting it returned no atoms, and min()/max() of the empty
    resid list raised, which killed the whole effect before the structure was
    ever sent to the viewport: a black viewer and dead selects, from a file
    that was perfectly fine.
    """
    chainids = list(chainids)
    if not chainids:
        return None, None
    chain_1 = current_1 if current_1 in chainids else chainids[0]
    chain_2 = current_2 if current_2 in chainids else chainids[-1]
    return chain_1, chain_2


def describe_linker(protease, length, upstream, downstream, max_linker=MAX_LINKER):
    """
    The text the Cleavage site card shows: the composed linker, what the
    construct cleaves into, the scar on the downstream domain, and anything
    that would stop the cut happening or make it happen twice.

    A junction too long for pyDisgro is still described, with the warning
    first. Whether it can be cleaved scarlessly is a property of the two
    sequences and does not stop being true because the linker cannot be
    built: refusing to say anything here just makes the panel look broken.

    Kept out of the reactive so it can be tested without a browser.
    """
    lines = []
    if length > max_linker:
        lines.append("WARNING:        {} residues is over the {} residue pyDisgro "
                     "limit, so fuse will not build this junction. Trim the "
                     "termini or try the other orientation.".format(length, max_linker))
    try:
        linker, info = design_linker(protease, length, downstream_seq=downstream)
    except ValueError as exc:
        return "\n".join(lines + [str(exc)])
    outcome = cleavage_outcome(protease, linker, upstream, downstream)
    lines.append("Linker ({} aa): {}".format(len(linker), linker))
    lines.append("Cleaves to:     ...{} + {}".format(
        protease.p_side, outcome["downstream_nterm"] or ""))
    scar = outcome["scar_downstream"]
    if scar == 0:
        supplied = downstream[:info["scarless_prefix"]]
        lines.append("Scar:           none"
                     + (", the domain's own {} supplies P'".format(supplied)
                        if supplied else ", this site adds nothing downstream"))
    else:
        lines.append("Scar:           {} residue(s) ({}) before the downstream domain"
                     .format(scar, info["added_p_prime"]))
    if info["blocked_by"]:
        lines.append("WARNING:        {} at P1' blocks cleavage by {}"
                     .format(info["blocked_by"], protease.name))
    # the site occurring anywhere else cuts the construct in two
    hits = scan_offtarget(upstream + linker + downstream, proteases=[protease],
                          exclude_span=outcome["span"])
    if hits:
        lines.append("WARNING:        site also occurs at {} in the construct"
                     .format(", ".join(str(pos + 1) for _, pos, _ in hits)))
    else:
        lines.append("Off-target:     none in the two selected chains")
    return "\n".join(lines)


app_ui = ui.page_fluid(
    ui.h2("Calculate Linker Length"),
    ui.input_file("pdbfile", "Upload a PDB file", accept=[".pdb"]),
    ui.output_ui("ngl_viewer"),
    ui.HTML("""
      <div id="viewport" style="width:800px; height:600px;"></div>
      <script src="https://unpkg.com/ngl@latest/dist/ngl.js"></script>
      <script>
      var stage = new NGL.Stage("viewport");
      window.addEventListener("resize", function(){ stage.handleResize(); }, false);
      Shiny.addCustomMessageHandler("load_pdb", function(message) {
          stage.removeAllComponents();
          var byteChars = atob(message.file_content);
          var byteNumbers = new Array(byteChars.length);
          for (var i = 0; i < byteChars.length; i++) {
              byteNumbers[i] = byteChars.charCodeAt(i);
          }
          var byteArray = new Uint8Array(byteNumbers);
          var blob = new Blob([byteArray], {type: "text/plain"});
          stage.loadFile(blob, { ext: "pdb" }).then(function(comp) {
              comp.addRepresentation("cartoon");
              comp.autoView();
              message.coords.forEach(function(c) {
                  var shape = new NGL.Shape("marker");
                  shape.addSphere([c.x, c.y, c.z], [1,0,0], 1.0);
                  stage.addComponentFromObject(shape).addRepresentation("surface");
              });
          });
      });
      </script>
      """),
    ui.layout_columns(
        ui.card(
            ui.card_header("Start Path"),
            ui.input_select("sel_chain1", "Select protein chain", {"A": "Chain A"}),
            ui.input_numeric("startres", "Select Residue", 1000, min=1, max=1000),
            ui.output_text("res_val_1"),
        ),
        ui.card(
            ui.card_header("End Path"),
            ui.input_select("sel_chain2", "Select protein chain", {"A": "Chain A"}),
            ui.input_numeric("endres", "Select Residue", 1, min=1, max=1000),
            ui.output_text("res_val_2"),
        ),
    ),
    ui.input_action_button("calcpath", "Calculate Shortest Path"),
    ui.output_text_verbatim("showlen"),
    ui.card(
        ui.card_header("Cleavage site (optional)"),
        ui.input_select("protease", "Protease", PROTEASE_CHOICES, selected=""),
        ui.input_numeric("linkerlen", "Linker length (0 = use the length above)",
                         0, min=0, max=MAX_LINKER),
        ui.output_text_verbatim("showlinker"),
    ),
)


def server(input, output, session):
    @render.text
    def res_val_1():
        return "Current selection: ChainID {} and Residue {}".format(
            input.sel_chain1(), input.startres())

    @render.text
    def res_val_2():
        return "Current selection: ChainID {} and Residue {}".format(
            input.sel_chain2(), input.endres())

    @reactive.effect
    async def loadpdb():
        fileinfo = input.pdbfile()
        if not fileinfo:
            return
        filepath = fileinfo[0]["datapath"]
        u_in = MDAnalysis.Universe(filepath)
        chainids = sorted(set().union(*[set(i) for i in u_in.segments.chainIDs]))
        if not chainids:
            return
        chain_1, chain_2 = usable_chains(chainids, input.sel_chain1(), input.sel_chain2())
        ui.update_select("sel_chain1", choices={i: "Chain {}".format(i) for i in chainids}, selected=chain_1)
        ui.update_select("sel_chain2", choices={i: "Chain {}".format(i) for i in chainids}, selected=chain_2)
        c1 = u_in.select_atoms("protein and chainID {}".format(chain_1))
        c2 = u_in.select_atoms("protein and chainID {}".format(chain_2))
        if not len(c1.residues) or not len(c2.residues):
            # still send the structure: a viewport with the protein in it and
            # no usable selection is far easier to make sense of than a black one
            with open(filepath, "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode("utf-8")
            await session.send_custom_message("load_pdb", {"file_content": b64, "coords": []})
            return
        c1_max, c1_min = max(c1.residues.resids), min(c1.residues.resids)
        c2_max, c2_min = max(c2.residues.resids), min(c2.residues.resids)
        ui.update_numeric("startres", min=int(c1_min), max=int(c1_max),
                          value=int(min(max(input.startres(), c1_min), c1_max)))
        ui.update_numeric("endres", min=int(c2_min), max=int(c2_max),
                          value=int(min(max(input.endres(), c2_min), c2_max)))
        with open(filepath, "rb") as f:
            content = f.read()
        b64 = base64.b64encode(content).decode("utf-8")
        await session.send_custom_message("load_pdb", {"file_content": b64, "coords": []})

    @reactive.calc
    @reactive.event(input.calcpath)
    def path():
        fileinfo = input.pdbfile()
        filepath = fileinfo[0]["datapath"]
        u_in = MDAnalysis.Universe(filepath)
        sel_start = "chainID {} and resid {}".format(input.sel_chain1(), input.startres())
        sel_end = "chainID {} and resid {}".format(input.sel_chain2(), input.endres())
        return shortest_linker_path(
            u_in, sel_start, sel_end, gridstep=1, padding=4, rad=3,
            progress=lambda m: print("[linker]", m),
        )

    @reactive.effect
    @reactive.event(input.calcpath)
    async def renderpath():
        try:
            fileinfo = input.pdbfile()
            filepath = fileinfo[0]["datapath"]
            with open(filepath, "rb") as f:
                content = f.read()
            _, path_u = path()
            coords = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
                      for p in path_u.atoms.positions]
            b64 = base64.b64encode(content).decode("utf-8")
            await session.send_custom_message("load_pdb", {"file_content": b64, "coords": coords})
        except Exception as e:  # noqa: BLE001
            print("error in renderpath", e)

    @output
    @render.text
    async def showlen():
        if input.calcpath() == 0:
            return "Calculate shortest path to estimate minimum linker length"
        length, _ = path()
        minimum, buffered = residues_for_length(length, buffer=5)
        return (
            "Minimum linker length is {}Å\n"
            "This requires at least {} amino acids (3.8Å/aa).\n"
            "Add 5 as a buffer: {} amino acids".format(round(length, 2), minimum, buffered)
        )


    def junction_sequences():
        """
        (upstream, downstream) sequences either side of the junction, as the
        two selections define it. The downstream one is what a cleavage site's
        P' side lands on, so it decides whether the junction can be scarless.
        """
        fileinfo = input.pdbfile()
        records = read_pdb_records(fileinfo[0]["datapath"])
        upstream = records_to_sequence(records, input.sel_chain1(),
                                       last=int(input.startres()))
        downstream = records_to_sequence(records, input.sel_chain2(),
                                         first=int(input.endres()))
        return upstream, downstream

    @output
    @render.text
    def showlinker():
        name = input.protease()
        if not name:
            return "Pick a protease to compose a linker carrying its site."
        protease = PROTEASES[name]
        if input.calcpath() == 0:
            return "Calculate the shortest path first, or set a linker length."
        length, _ = path()
        _, buffered = residues_for_length(length, buffer=5)
        wanted = int(input.linkerlen()) or buffered
        try:
            upstream, downstream = junction_sequences()
        except Exception as exc:  # noqa: BLE001
            return "could not read the sequence: {}".format(exc)
        return describe_linker(protease, wanted, upstream, downstream)


app = App(app_ui, server)
