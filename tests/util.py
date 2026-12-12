import numpy as np
import tskit

import sc2ts
from sc2ts import data_import
from sc2ts import inference as si


def reference_sequence():
    """The built-in SARS-CoV-2 reference, with "X" prepended (1-based)."""
    _, sequence = data_import.read_fasta(data_import.data_path / "reference.fasta")
    return sequence


def reference_array():
    """The built-in SARS-CoV-2 reference as a char array with "X" at index 0."""
    return np.array(list(reference_sequence()))


def initial_ts(problematic_sites=None):
    """
    Build an initial tree sequence using the built-in SARS-CoV-2 reference.
    This mirrors what the CLI does by default (see ``sc2ts.cli.get_reference``).
    """
    return si.initial_ts(
        reference_sequence=reference_sequence(),
        reference_id=sc2ts.REFERENCE_STRAIN,
        reference_date=sc2ts.REFERENCE_DATE,
        problematic_sites=problematic_sites,
    )


def get_match_db(ts, db_path, samples, date, num_mismatches):
    si.MatchDb.initialise(db_path)
    match_db = si.MatchDb(db_path)
    match_db.add(samples, date, num_mismatches)
    match_db.create_mask_table(ts)
    return match_db


def example_binary(n, date="2020-01-01"):
    base = initial_ts()
    tables = base.dump_tables()
    tree = tskit.Tree.generate_balanced(n, span=base.sequence_length)
    binary_tables = tree.tree_sequence.dump_tables()
    binary_tables.nodes.time += 1
    tables.nodes.time += np.max(binary_tables.nodes.time) + 1
    binary_tables.edges.child += len(tables.nodes)
    binary_tables.edges.parent += len(tables.nodes)
    for j, node in enumerate(binary_tables.nodes):
        md = {}
        if node.flags == tskit.NODE_IS_SAMPLE:
            md["strain"] = f"x{j}"
            md["date"] = date
        tables.nodes.append(node.replace(metadata=md))
    for edge in binary_tables.edges:
        tables.edges.append(edge)
    # FIXME brittle
    tables.edges.add_row(0, base.sequence_length, parent=1, child=tree.root + 2)
    tables.sort()
    return tables.tree_sequence()


def parents_differ_intervals(ts, path):
    """
    The interval for each breakpoint of the specified HMM path as sc2ts
    computed it before tsls returned them: the breakpoint can be anywhere
    between the sites at which the parents either side of it differ. If
    they don't differ on one side, the interval extends to the end of the
    parent's segment.
    """
    parents = [seg.parent for seg in path]
    H = si.extract_haplotypes(ts, parents)
    intervals = []
    for j in range(len(parents) - 1):
        parents_differ = np.where(H[j] != H[j + 1])[0]
        pos = ts.sites_position[parents_differ].astype(int)
        right_index = np.searchsorted(pos, path[j].right)
        if right_index > 0:
            left = pos[right_index - 1] + 1
        else:
            left = path[j].left
        if right_index < len(pos):
            right = pos[right_index]
        else:
            right = path[j + 1].right
        intervals.append((int(left), int(right)))
    return intervals


def equal_cost_intervals(ts, h, path):
    """
    The interval for each breakpoint of the specified HMM path for the
    haplotype h, found by moving the breakpoint a site at a time for as
    long as the number of mismatches stays the same and both segments keep
    a site. With sc2ts's HMM parameters, which are the same at every site,
    these are the positions of the breakpoint with the same likelihood.

    The breakpoint can be at any position from one past the last site that
    must be copied from the parent on the left, to the first site that
    must be copied from the parent on the right.
    """
    position = ts.sites_position.astype(int)
    H = si.node_haplotypes(ts, [seg.parent for seg in path])
    observed = h != si.MISSING
    intervals = []
    for j in range(len(path) - 1):
        # The change in the number of mismatches when a site is copied from
        # the parent on the left rather than the one on the right
        delta = (observed & (h != H[j])).astype(int) - (observed & (h != H[j + 1]))
        # The first site of the segment on the left, the first of the
        # segment on the right, and the last of the segment on the right
        start = np.searchsorted(position, path[j].left)
        site = np.searchsorted(position, path[j].right)
        end = np.searchsorted(position, path[j + 1].right) - 1
        first = site
        while first - 1 > start and delta[first - 1] == 0:
            first -= 1
        last = site
        while last + 1 <= end and delta[last] == 0:
            last += 1
        intervals.append((int(position[first - 1]) + 1, int(position[last])))
    return intervals
