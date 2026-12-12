import hashlib
import json

import msprime
import numpy as np
import numpy.testing as nt
import pandas as pd
import pytest
import tskit
import util

import sc2ts
from sc2ts import core, debug, jit, tree_ops, validation
from sc2ts import inference as si


@pytest.fixture
def fx_ts_min_2020_02_15(fx_ts_map):
    ts = fx_ts_map["2020-02-15"]
    return si.minimise_metadata(ts)


def assert_sequences_equal(ts1, ts2):
    """
    Check that the variation data for the specifed tree sequences
    is identical.
    """
    ts1.tables.sites.assert_equals(ts2.tables.sites)
    for var1, var2 in zip(ts1.variants(), ts2.variants()):
        states1 = np.array(var1.alleles)[var1.genotypes]
        states2 = np.array(var2.alleles)[var2.genotypes]
        np.testing.assert_array_equal(states1, states2)


def run_extend(dataset, base_ts, date, match_db, **kwargs):
    return si.extend(
        dataset=dataset.path,
        base_ts=base_ts.path,
        date=date,
        match_db=match_db.path,
        **kwargs,
    )


def recombinant_example_1(ts_map):
    """
    Example recombinant created by cherry picking two samples that differ
    by mutations on either end of the genome, and smushing them together.
    Note there's only two mutations needed, so we need to set num_mismatches=2
    """
    ts = ts_map["2020-02-13"]
    strains = ["SRR11597188", "SRR11597163"]
    nodes = [
        ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index(strain)]
        for strain in strains
    ]
    assert nodes == [31, 45]
    # Site positions
    # SRR11597188 36  [(871, 'G'), (3027, 'G'), (3787, 'T')]
    # SRR11597163 51  [(15324, 'T'), (29303, 'T')]
    H = ts.genotype_matrix(samples=nodes, alleles=tuple("ACGT-")).T
    bp = 10_000
    h = H[0].copy().astype(np.int8)
    h[bp:] = H[1][bp:]

    s = si.Sample("frankentype", "2020-02-14", haplotype=h)
    return ts, s


def test_get_group_strains(fx_ts_map):
    ts = fx_ts_map["2020-02-13"]
    groups = si.get_group_strains(ts)
    assert len(groups) > 0
    for group_id, strains in groups.items():
        m = hashlib.md5()
        for strain in sorted(strains):
            m.update(strain.encode())
        assert group_id == m.hexdigest()


class TestRecombinantHandling:
    def test_get_recombinant_strains_ex1(self, fx_recombinant_example_1):
        d = si.get_recombinant_strains(fx_recombinant_example_1)
        assert d == {55: ["recombinant_example_1_0", "recombinant_example_1_1"]}

    def test_get_recombinant_strains_ex2(self, fx_recombinant_example_2):
        d = si.get_recombinant_strains(fx_recombinant_example_2)
        assert d == {56: ["recombinant_114:29825"]}

    def test_get_recombinant_strains_ex4(self, fx_recombinant_example_4):
        d = si.get_recombinant_strains(fx_recombinant_example_4)
        assert d == {56: ["recombinant_114:29825"]}

    def test_recombinant_example_1(self, fx_recombinant_example_1):
        ts = fx_recombinant_example_1
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        samples = ts.samples()
        for s in ["recombinant_example_1_0", "recombinant_example_1_1"]:
            u = samples[samples_strain.index(s)]
            node = ts.node(u)
            md = node.metadata["sc2ts"]
            assert md["breakpoint_intervals"] == [[3788, 11083]]
            assert md["hmm_match"]["path"] == [
                {"left": 0, "parent": 31, "right": 11083},
                {"left": 11083, "parent": 46, "right": 29904},
            ]

    def test_recombinant_example_2(self, fx_recombinant_example_2):
        ts = fx_recombinant_example_2
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        u = ts.samples()[samples_strain.index("recombinant_114:29825")]
        node = ts.node(u)
        md = node.metadata["sc2ts"]
        assert md["breakpoint_intervals"] == [[114, 29825]]
        assert md["hmm_match"]["path"] == [
            {"left": 0, "parent": 53, "right": 29825},
            {"left": 29825, "parent": 54, "right": 29904},
        ]

    def test_recombinant_example_3(self, fx_recombinant_example_3):
        ts = fx_recombinant_example_3
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        u = ts.samples()[samples_strain.index("recombinant_114:15001:15010:29825")]
        node = ts.node(u)
        md = node.metadata["sc2ts"]
        assert md["breakpoint_intervals"] == [[114, 15001], [15010, 29825]]
        assert md["hmm_match"]["path"] == [
            {"left": 0, "parent": 53, "right": 15001},
            {"left": 15001, "parent": 54, "right": 29825},
            {"left": 29825, "parent": 55, "right": 29904},
        ]


class TestSolveNumMismatches:
    @pytest.mark.parametrize(
        ["k", "expected_rho"],
        [(2, 0.0001904), (3, 2.50582e-06), (4, 3.297146e-08), (1000, 0)],
    )
    def test_examples(self, k, expected_rho):
        mu, rho = si.solve_num_mismatches(k)
        assert mu == 0.0125
        nt.assert_almost_equal(rho, expected_rho)


class TestInitialTs:
    def test_reference_sequence(self):
        ts = util.initial_ts()
        assert "genbank_id" not in ts.reference_sequence.metadata
        assert ts.reference_sequence.data == util.reference_sequence()

    def test_reference_node(self):
        ts = util.initial_ts()
        assert ts.num_samples == 0
        node = ts.node(1)
        assert node.time == 0
        assert node.metadata == {
            "date": "2019-12-26",
            "strain": "Wuhan/Hu-1/2019",
            "sc2ts": {"notes": "Reference sequence"},
        }
        assert node.flags == sc2ts.NODE_IS_REFERENCE

    def test_custom_reference(self):
        seq = "ACGTACGTACGTAACCGGTT"
        ts = si.initial_ts(
            reference_sequence="X" + seq,
            reference_id="chr_test",
            reference_date="2020-05-01",
        )
        # sequence_length and number of sites are driven by the reference length
        # (with the "X" prepended at position 0 for 1-based coordinates).
        assert ts.sequence_length == len(seq) + 1
        assert ts.num_sites == len(seq)
        assert ts.reference_sequence.data == "X" + seq
        # Ancestral states match the reference (1-based coordinates).
        for site in ts.sites():
            assert site.ancestral_state == seq[int(site.position) - 1]
        # Identity comes from the supplied values, not SARS-CoV-2.
        assert "genbank_id" not in ts.reference_sequence.metadata
        node = ts.node(1)
        assert node.metadata["strain"] == "chr_test"
        assert node.metadata["date"] == "2020-05-01"


class TestTinyGenomeInference:
    """
    Run the full inference pipeline over a tiny synthetic genome with a handful
    of samples, and check the resulting tree and mutations explicitly.
    """

    # A 30bp reference and three samples, each the reference with a single known
    # point mutation at a known (0-based) position.
    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"
    plants = {
        "s0": (4, "T"),  # ref C -> T
        "s1": (12, "A"),  # ref G -> A
        "s2": (21, "A"),  # ref C -> A
    }

    def build(self, tmp_path):
        ref = self.reference
        alignments = {}
        for name, (pos, base) in self.plants.items():
            h = list(ref)
            assert h[pos] != base
            h[pos] = base
            alignments[name] = jit.encode_alleles(np.array(h))
        ds = sc2ts.dataset.tmp_dataset(
            tmp_path / "ds.zarr",
            alignments,
            date="2020-01-01",
            contig_id="chr_test",
        )
        base_ts = si.initial_ts(
            reference_sequence="X" + ref,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        base_path = tmp_path / "base.ts"
        base_ts.dump(base_path)
        si.MatchDb.initialise(tmp_path / "match.db")
        ts = si.extend(
            dataset=ds.path,
            base_ts=str(base_path),
            date="2020-01-01",
            match_db=str(tmp_path / "match.db"),
            min_group_size=1,
            num_threads=0,
        )
        return ts

    def test_dimensions(self, tmp_path):
        ts = self.build(tmp_path)
        assert ts.sequence_length == len(self.reference) + 1
        assert ts.num_sites == len(self.reference)
        assert ts.num_samples == len(self.plants)
        assert ts.num_trees == 1
        # Ancestral states are the reference bases (1-based coordinates).
        for site in ts.sites():
            assert site.ancestral_state == self.reference[int(site.position) - 1]

    def test_mutations(self, tmp_path):
        ts = self.build(tmp_path)
        # Exactly the planted mutations appear, at the expected positions and
        # with the expected derived states.
        observed = sorted(
            (int(ts.sites_position[m.site]), m.derived_state) for m in ts.mutations()
        )
        expected = sorted((pos + 1, base) for (pos, base) in self.plants.values())
        assert observed == expected

        # Each mutation is carried by exactly the sample that introduced it.
        strain_to_node = {ts.node(u).metadata["strain"]: u for u in ts.samples()}
        for name, (pos, base) in self.plants.items():
            node = strain_to_node[name]
            mut_ids = np.where(ts.mutations_node == node)[0]
            assert len(mut_ids) == 1
            mut = ts.mutation(mut_ids[0])
            assert mut.derived_state == base
            assert int(ts.sites_position[mut.site]) == pos + 1
            assert mut.parent == tskit.NULL

    def test_topology(self, tmp_path):
        ts = self.build(tmp_path)
        tree = ts.first()
        (reference_node,) = [u for u in ts.nodes() if u.flags & sc2ts.NODE_IS_REFERENCE]
        # Every sample descends from the reference node.
        for u in ts.samples():
            v = u
            while v != tskit.NULL and v != reference_node.id:
                v = tree.parent(v)
            assert v == reference_node.id


class TestMatchTsls:
    def match_tsls(self, samples, ts, mirror_coordinates=False, **kwargs):
        si.match_tsls(
            samples=samples,
            ts=ts,
            num_mismatches=3,
            mismatch_threshold=20,
            mirror_coordinates=mirror_coordinates,
            **kwargs,
        )
        return [s.hmm_match for s in samples]

    @pytest.mark.parametrize("mirror", [False, True])
    def test_match_reference(self, mirror):
        ts = util.initial_ts()
        tables = ts.dump_tables()
        tables.sites.truncate(20)
        ts = tables.tree_sequence()
        alignment = util.reference_array()
        alignment[0] = "A"
        a = jit.encode_alleles(alignment)
        h = a[ts.sites_position.astype(int)]
        samples = [si.Sample("test", "2020-01-01", haplotype=h)]
        matches = self.match_tsls(samples, ts, mirror_coordinates=mirror)
        assert matches[0].breakpoints == [0, ts.sequence_length]
        assert matches[0].parents == [ts.num_nodes - 1]
        assert len(matches[0].mutations) == 0

    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("site_id", [0, 10, 19])
    def test_match_reference_one_mutation(self, mirror, site_id):
        ts = util.initial_ts()
        tables = ts.dump_tables()
        tables.sites.truncate(20)
        ts = tables.tree_sequence()
        alignment = util.reference_array()
        alignment[0] = "A"
        a = jit.encode_alleles(alignment)
        h = a[ts.sites_position.astype(int)]
        samples = [si.Sample("test", "2020-01-01", haplotype=h)]
        # Mutate to gap
        h[site_id] = sc2ts.IUPAC_ALLELES.index("-")
        matches = self.match_tsls(samples, ts, mirror_coordinates=mirror)
        assert matches[0].breakpoints == [0, ts.sequence_length]
        assert matches[0].parents == [ts.num_nodes - 1]
        assert len(matches[0].mutations) == 1
        mut = matches[0].mutations[0]
        assert mut.site_id == site_id
        assert mut.site_position == ts.sites_position[site_id]
        assert mut.derived_state == "-"
        assert mut.inherited_state == ts.site(site_id).ancestral_state
        assert not mut.is_reversion
        assert not mut.is_immediate_reversion

    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("allele", range(5))
    def test_match_reference_all_same(self, mirror, allele):
        ts = util.initial_ts()
        tables = ts.dump_tables()
        tables.sites.truncate(20)
        ts = tables.tree_sequence()
        alignment = util.reference_array()
        alignment[0] = "A"
        a = jit.encode_alleles(alignment)
        ref = a[ts.sites_position.astype(int)]
        h = np.zeros_like(ref) + allele
        samples = [si.Sample("test", "2020-01-01", haplotype=h)]
        matches = self.match_tsls(samples, ts, mirror_coordinates=mirror)
        assert matches[0].breakpoints == [0, ts.sequence_length]
        assert matches[0].parents == [ts.num_nodes - 1]
        muts = matches[0].mutations
        assert len(muts) > 0
        assert len(muts) == np.sum(ref != allele)
        for site_id, mut in zip(np.where(ref != allele)[0], muts):
            assert mut.site_id == site_id
            assert mut.derived_state == sc2ts.IUPAC_ALLELES[allele]

    def _extra_node_setup(self, node_time, site_id=5):
        # A truncated reference tree sequence with one extra node hanging off
        # the reference (node 1), carrying a single distinguishing mutation.
        ts = util.initial_ts()
        tables = ts.dump_tables()
        tables.sites.truncate(20)
        # Lift the base times so the reference sits well above time zero,
        # mimicking a base_ts after several days of time increments. This
        # leaves room to attach both present (positive-time) and future
        # (negative-time) nodes below the reference.
        tables.nodes.time += 10
        ancestral = tables.sites[site_id].ancestral_state
        derived = "A" if ancestral != "A" else "C"
        u = tables.nodes.add_row(
            flags=tskit.NODE_IS_SAMPLE,
            time=node_time,
            metadata={"strain": "extra", "date": "2030-01-01"},
        )
        tables.edges.add_row(0, ts.sequence_length, parent=1, child=u)
        tables.mutations.add_row(site=site_id, node=u, derived_state=derived)
        tables.sort()
        tables.build_index()
        ts = tables.tree_sequence()
        # A sample whose haplotype exactly matches the extra node.
        alignment = util.reference_array()
        alignment[0] = "A"
        h = jit.encode_alleles(alignment)[ts.sites_position.astype(int)]
        h[site_id] = sc2ts.IUPAC_ALLELES.index(derived)
        sample = si.Sample("test", "2020-01-01", haplotype=h)
        return ts, u, sample, site_id

    def test_matches_to_present_node(self):
        # Sanity check: an ordinary (non-future) node that is an exact match IS
        # copied from. This is the behaviour we suppress for future nodes.
        ts, u, sample, site_id = self._extra_node_setup(node_time=0.5)
        matches = self.match_tsls([sample], ts)
        assert matches[0].parents == [u]
        assert len(matches[0].mutations) == 0

    def test_matches_to_node_at_time_zero(self):
        # The boundary: detach_future_nodes uses a strict < 0, so a node at
        # exactly time zero is still a valid copying target. This is what lets
        # a sample added on one day be copied from on the next.
        ts, u, sample, site_id = self._extra_node_setup(node_time=0)
        matches = self.match_tsls([sample], ts)
        assert matches[0].parents == [u]
        assert len(matches[0].mutations) == 0

    def test_no_match_to_future_node(self):
        # A future (negative-time) node that is an exact match must NOT be
        # copied from; the sample falls back to the reference and carries the
        # differing site as a mutation.
        ts, u, sample, site_id = self._extra_node_setup(node_time=-5)
        matches = self.match_tsls([sample], ts)
        assert u not in matches[0].parents
        assert matches[0].parents == [1]
        assert len(matches[0].mutations) == 1
        assert matches[0].mutations[0].site_id == site_id


class TestMirrorTsCoords:
    def test_dense_sites_example(self):
        tree = tskit.Tree.generate_balanced(2, span=10)
        tables = tree.tree_sequence.dump_tables()
        tables.sites.add_row(0, "A")
        tables.sites.add_row(2, "C")
        tables.sites.add_row(5, "-")
        tables.sites.add_row(8, "G")
        tables.sites.add_row(9, "T")
        ts1 = tables.tree_sequence()
        ts2 = sc2ts.inference.mirror_ts_coordinates(ts1)
        assert ts2.num_sites == ts1.num_sites
        assert list(ts2.sites_position) == [0, 1, 4, 7, 9]
        assert "".join(site.ancestral_state for site in ts2.sites()) == "TG-CA"

    def test_sparse_sites_example(self):
        tree = tskit.Tree.generate_balanced(2, span=100)
        tables = tree.tree_sequence.dump_tables()
        tables.sites.add_row(10, "A")
        tables.sites.add_row(12, "C")
        tables.sites.add_row(15, "-")
        tables.sites.add_row(18, "G")
        tables.sites.add_row(19, "T")
        ts1 = tables.tree_sequence()
        ts2 = sc2ts.inference.mirror_ts_coordinates(ts1)
        assert ts2.num_sites == ts1.num_sites
        assert list(ts2.sites_position) == [80, 81, 84, 87, 89]
        assert "".join(site.ancestral_state for site in ts2.sites()) == "TG-CA"

    def check_double_mirror(self, ts):
        mirror = sc2ts.inference.mirror_ts_coordinates(ts)
        for h1, h2 in zip(ts.haplotypes(), mirror.haplotypes()):
            assert h1 == h2[::-1]
        double_mirror = sc2ts.inference.mirror_ts_coordinates(mirror)
        ts.tables.assert_equals(double_mirror.tables)

    @pytest.mark.parametrize("n", [2, 3, 13, 20])
    def test_single_tree_no_mutations(self, n):
        ts = msprime.sim_ancestry(n, random_seed=42)
        self.check_double_mirror(ts)

    @pytest.mark.parametrize("n", [2, 3, 13, 20])
    def test_multiple_trees_no_mutations(self, n):
        ts = msprime.sim_ancestry(
            n,
            sequence_length=100,
            recombination_rate=1,
            random_seed=420,
        )
        assert ts.num_trees > 1
        self.check_double_mirror(ts)

    @pytest.mark.parametrize("n", [2, 3, 13, 20])
    def test_single_tree_mutations(self, n):
        ts = msprime.sim_ancestry(n, sequence_length=100, random_seed=42234)
        ts = msprime.sim_mutations(ts, rate=0.01, random_seed=32234)
        assert ts.num_sites > 2
        self.check_double_mirror(ts)

    @pytest.mark.parametrize("n", [2, 3, 13, 20])
    def test_multiple_tree_mutations(self, n):
        ts = msprime.sim_ancestry(
            n, sequence_length=100, recombination_rate=0.1, random_seed=1234
        )
        ts = msprime.sim_mutations(ts, rate=0.1, random_seed=334)
        assert ts.num_sites > 2
        assert ts.num_trees > 2
        self.check_double_mirror(ts)

    def test_high_recomb_mutation(self):
        # Example that's saturated for muts and recombs
        ts = msprime.sim_ancestry(
            10, sequence_length=10, recombination_rate=10, random_seed=1
        )
        assert ts.num_trees == 10
        ts = msprime.sim_mutations(ts, rate=1, random_seed=1)
        assert ts.num_sites == 10
        assert ts.num_mutations > 10
        self.check_double_mirror(ts)


class TestCheckSeedGroups:
    metadata = {
        "a": {"date": "2021-01-03"},
        "b": {"date": "2021-01-01"},
        "c": {"date": "2021-01-02"},
    }

    def test_empty(self):
        assert si.check_seed_groups([], self.metadata) == []

    def test_groups(self):
        result = si.check_seed_groups([["a", "b"], ["c"]], self.metadata)
        assert [g.strains for g in result] == [("a", "b"), ("c",)]

    def test_tuples_accepted(self):
        result = si.check_seed_groups([("a",)], self.metadata)
        assert [g.strains for g in result] == [("a",)]

    def test_group_gets_minimum_date(self):
        result = si.check_seed_groups([["a", "b"]], self.metadata)
        assert result[0].date == "2021-01-01"

    def test_singleton_gets_own_date(self):
        result = si.check_seed_groups([["a"]], self.metadata)
        assert result[0].date == "2021-01-03"

    def test_multiple_groups(self):
        result = si.check_seed_groups([["a"], ["b", "c"]], self.metadata)
        assert [(g.strains, g.date) for g in result] == [
            (("a",), "2021-01-03"),
            (("b", "c"), "2021-01-01"),
        ]

    def test_bare_string_raises(self):
        with pytest.raises(ValueError, match="must be a list of strain IDs"):
            si.check_seed_groups(["a"], self.metadata)

    def test_empty_group_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            si.check_seed_groups([[]], self.metadata)

    def test_non_string_strain_raises(self):
        with pytest.raises(ValueError, match="must be strings"):
            si.check_seed_groups([["a", 7]], self.metadata)

    def test_duplicate_strain_raises(self):
        with pytest.raises(ValueError, match="more than one seed group"):
            si.check_seed_groups([["a", "b"], ["a"]], self.metadata)

    def test_duplicate_within_group_raises(self):
        with pytest.raises(ValueError, match="more than one seed group"):
            si.check_seed_groups([["a", "a"]], self.metadata)

    def test_missing_strain_raises(self):
        with pytest.raises(ValueError, match="not in dataset"):
            si.check_seed_groups([["a", "nosuchstrain"]], self.metadata)


class TestInferSeedGroupRoot:
    # A 30bp reference, so that a group's inferred ancestor can be checked
    # against known haplotypes without running the full pipeline.
    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"

    @property
    def base_ts(self):
        return si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )

    def haplotype(self, mutations=None):
        h = list(self.reference)
        for pos, base in (mutations or {}).items():
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def infer(self, haplotypes):
        ts = self.base_ts
        samples = [si.Sample(f"s{j}", haplotype=h) for j, h in enumerate(haplotypes)]
        return si.infer_seed_group_root(ts, samples, si.reference_haplotype(ts))

    def test_single_haplotype(self):
        h = self.haplotype({4: "T"})
        root = self.infer([h])
        # Nothing to infer over one sample: the ancestor is the sample.
        nt.assert_array_equal(root, h)
        assert root is not h

    def test_identical_to_reference(self):
        reference = si.reference_haplotype(self.base_ts)
        root = self.infer([self.haplotype(), self.haplotype()])
        # No mutations, so there is no tree to infer and the ancestor is the
        # reference.
        nt.assert_array_equal(root, reference)

    def test_shared_derived_allele(self):
        reference = si.reference_haplotype(self.base_ts)
        haplotypes = [
            self.haplotype({4: "T", 12: "A"}),
            self.haplotype({4: "T", 21: "A"}),
        ]
        root = self.infer(haplotypes)
        # The ancestor carries the shared mutation but neither private one.
        expected = reference.copy()
        expected[4] = jit.encode_alleles(np.array(["T"]))[0]
        nt.assert_array_equal(root, expected)

    def test_all_missing_site_is_missing(self):
        haplotypes = []
        for pos in [12, 21]:
            h = self.haplotype({pos: "A"})
            h[4] = si.MISSING
            haplotypes.append(h)
        root = self.infer(haplotypes)
        # Every member is missing at site 4, so the ancestor is unknown there
        # rather than asserting the reference allele.
        assert root[4] == si.MISSING

    def test_partially_missing_site_takes_the_observed_allele(self):
        haplotypes = [self.haplotype({4: "T"}), self.haplotype()]
        haplotypes[1][4] = si.MISSING
        root = self.infer(haplotypes)
        # The one member that observed site 4 is derived there, and the other
        # tells us nothing, so the ancestor keeps the derived allele rather
        # than falling back to the reference.
        assert root[4] != si.MISSING
        assert core.IUPAC_ALLELES[root[4]] == "T"

    def test_partially_missing_site_with_two_observations(self):
        # Two members observed the reference allele and one is missing, so the
        # ancestor is the reference here and the missing member is not what
        # decides it.
        haplotypes = [self.haplotype({12: "A"}), self.haplotype({21: "A"})]
        haplotypes.append(self.haplotype())
        haplotypes[2][4] = si.MISSING
        root = self.infer(haplotypes)
        assert core.IUPAC_ALLELES[root[4]] == self.reference[4]


class TestFlatGroupTs:
    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"

    @property
    def base_ts(self):
        return si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )

    def haplotype(self, mutations=None):
        h = list(self.reference)
        for pos, base in (mutations or {}).items():
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def sample(self, strain, mutations=None):
        sample = si.Sample(strain, date="2020-01-01", metadata={"date": "2020-01-01"})
        sample.haplotype = self.haplotype(mutations)
        sample.alignment_composition = {}
        sample.hmm_match = si.HmmMatch([si.PathSegment(0, 31, 1)], [])
        return sample

    def test_mutations_relative_to_ancestral_haplotype(self):
        ts = self.base_ts
        # An ancestral haplotype that is not the reference: the sample matches it
        # at position 4 and differs from it at 8.
        ancestral = self.haplotype({4: "T", 8: "A"})
        samples = [self.sample("a", {4: "T"})]
        flat_ts = si.flat_group_ts(ts, samples, ancestral)
        # Only position 8 is variable, and its ancestral state is the ancestral
        # haplotype's allele rather than the reference's.
        assert flat_ts.num_sites == 1
        site = flat_ts.site(0)
        assert site.position == 9
        assert site.ancestral_state == "A"
        assert [m.derived_state for m in site.mutations] == ["G"]

    def test_missing_reads_as_ancestral(self):
        ts = self.base_ts
        h = self.haplotype()
        h[4] = si.MISSING
        samples = [self.sample("a")]
        samples[0].haplotype = h
        flat_ts = si.flat_group_ts(ts, samples, self.haplotype({4: "T"}))
        assert flat_ts.num_mutations == 0

    def test_deletions_as_missing(self):
        ts = self.base_ts
        samples = [self.sample("a", {4: "-"})]
        reference = si.reference_haplotype(ts)
        assert si.flat_group_ts(ts, samples, reference).num_mutations == 1
        flat_ts = si.flat_group_ts(ts, samples, reference, deletions_as_missing=True)
        assert flat_ts.num_mutations == 0

    def test_bare_nodes_without_group_id(self):
        ts = self.base_ts
        samples = [self.sample("a", {4: "T"})]
        flat_ts = si.flat_group_ts(ts, samples, si.reference_haplotype(ts))
        assert flat_ts.num_samples == 1
        assert flat_ts.node(0).metadata == {}

    def test_full_metadata_with_group_id(self):
        ts = self.base_ts
        samples = [self.sample("a", {4: "T"})]
        flat_ts = si.flat_group_ts(
            ts, samples, si.reference_haplotype(ts), group_id="abc"
        )
        md = flat_ts.node(0).metadata
        assert md["date"] == "2020-01-01"
        assert md["sc2ts"]["group_id"] == "abc"
        assert md["sc2ts"]["hmm_match"] == samples[0].hmm_match.asdict()

    def test_missing_ancestral_allele_rejected(self):
        ts = self.base_ts
        ancestral = si.reference_haplotype(ts)
        ancestral[4] = si.MISSING
        with pytest.raises(AssertionError):
            si.flat_group_ts(ts, [self.sample("a")], ancestral)


class TestGroupMissingMask:
    """
    The mask is indexed by the *flat* tree's sites, which are a subset of the
    ARG's, so its columns line up with what infer_binary iterates over.
    """

    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"

    @property
    def base_ts(self):
        return si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )

    def haplotype(self, mutations=None):
        h = list(self.reference)
        for pos, base in (mutations or {}).items():
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def sample(self, strain, mutations=None, missing=()):
        sample = si.Sample(strain, date="2020-01-01", metadata={"date": "2020-01-01"})
        sample.haplotype = self.haplotype(mutations)
        for pos in missing:
            sample.haplotype[pos] = si.MISSING
        sample.alignment_composition = {}
        sample.hmm_match = si.HmmMatch([si.PathSegment(0, 31, 1)], [])
        return sample

    def mask(self, samples, **kwargs):
        ts = self.base_ts
        reference = si.reference_haplotype(ts)
        flat_ts = si.flat_group_ts(ts, samples, reference, **kwargs)
        return si.group_missing_mask(ts, samples, flat_ts, **kwargs), flat_ts

    def test_shape(self):
        samples = [self.sample("a", {4: "T"}), self.sample("b", {8: "A"})]
        missing, flat_ts = self.mask(samples)
        assert missing.shape == (2, flat_ts.num_sites)
        assert missing.dtype == bool

    def test_no_missing_data(self):
        samples = [self.sample("a", {4: "T"}), self.sample("b", {8: "A"})]
        missing, _ = self.mask(samples)
        assert not np.any(missing)

    def test_columns_follow_flat_ts_sites(self):
        # "b" is missing at 8, where "a" is derived, so site 8 is in the flat ts
        # and must be marked missing for b and not for a. Site 4 is in the flat
        # ts too, so the mask has to be indexed by flat site rather than by
        # position in the ARG.
        samples = [
            self.sample("a", {4: "T", 8: "A"}),
            self.sample("b", missing=[8]),
        ]
        missing, flat_ts = self.mask(samples)
        nt.assert_array_equal(flat_ts.sites_position, [5, 9])
        nt.assert_array_equal(missing, [[False, False], [False, True]])

    def test_site_dropped_when_only_missing_member_differs(self):
        # Nothing observed differs from the reference, so there is no site in
        # the flat ts at all and the mask has no column for it.
        samples = [self.sample("a", missing=[4]), self.sample("b", {8: "A"})]
        missing, flat_ts = self.mask(samples)
        nt.assert_array_equal(flat_ts.sites_position, [9])
        nt.assert_array_equal(missing, [[False], [False]])

    def test_deletions_as_missing(self):
        samples = [self.sample("a", {4: "-"}), self.sample("b", {4: "T"})]
        missing, _ = self.mask(samples)
        # A deletion is a real allele by default.
        nt.assert_array_equal(missing, [[False], [False]])
        missing, _ = self.mask(samples, deletions_as_missing=True)
        nt.assert_array_equal(missing, [[True], [False]])

    def test_empty_samples(self):
        ts = self.base_ts
        reference = si.reference_haplotype(ts)
        flat_ts = si.flat_group_ts(ts, [], reference)
        missing = si.group_missing_mask(ts, [], flat_ts)
        assert missing.shape == (0, 0)


class TestPathHaplotype:
    """
    path_haplotype assembles the mosaic haplotype implied by an HMM copying
    path. Segments are half-open [left, right) intervals in genome position
    coordinates, i.e. PathSegment.contains vectorised over sites_position.
    """

    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"

    @property
    def base_ts(self):
        # 30 sites at 1-based positions 1..30; node 1 is the reference node.
        return si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )

    def two_parent_ts(self):
        """
        Return (ts, a, b) where a and b are node IDs whose haplotypes differ at
        every site: a is the reference and b is its complement.
        """
        ts = self.base_ts
        tables = ts.dump_tables()
        complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
        b = tables.nodes.add_row(time=0)
        tables.edges.add_row(0, tables.sequence_length, parent=0, child=b)
        for site in ts.sites():
            tables.mutations.add_row(
                site=site.id,
                node=b,
                derived_state=complement[site.ancestral_state],
            )
        tables.sort()
        tables.build_index()
        tables.compute_mutation_parents()
        return tables.tree_sequence(), 1, b

    def test_single_segment_is_parent_haplotype(self):
        ts = self.base_ts
        L = ts.sequence_length
        path = [si.PathSegment(0, L, 1)]
        nt.assert_array_equal(
            si.path_haplotype(ts, path), si.node_haplotypes(ts, [1])[0]
        )

    def test_two_segments_form_mosaic(self):
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        ha, hb = si.node_haplotypes(ts, [a, b])
        bp = 16
        h = si.path_haplotype(ts, [si.PathSegment(0, bp, a), si.PathSegment(bp, L, b)])
        left = ts.sites_position < bp
        nt.assert_array_equal(h[left], ha[left])
        nt.assert_array_equal(h[~left], hb[~left])
        # The mosaic is neither parent on its own.
        assert not np.array_equal(h, ha)
        assert not np.array_equal(h, hb)

    def test_segment_interval_is_half_open(self):
        # [left, right): a site exactly at left is covered, one exactly at right
        # is not. Use a single segment, because in a two-segment path the
        # following segment overwrites the boundary site and so would mask an
        # off-by-one here.
        ts, a, b = self.two_parent_ts()
        ha = si.node_haplotypes(ts, [a])[0]
        bp = 16
        (index,) = np.where(ts.sites_position == bp)
        assert len(index) == 1
        j = index[0]
        left = si.path_haplotype(ts, [si.PathSegment(0, bp, a)])
        assert left[j] == si.MISSING
        assert left[j - 1] == ha[j - 1]
        right = si.path_haplotype(ts, [si.PathSegment(bp, ts.sequence_length, a)])
        assert right[j] == ha[j]
        assert right[j - 1] == si.MISSING

    def test_breakpoint_site_taken_from_second_segment(self):
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        ha, hb = si.node_haplotypes(ts, [a, b])
        bp = 16
        h = si.path_haplotype(ts, [si.PathSegment(0, bp, a), si.PathSegment(bp, L, b)])
        (index,) = np.where(ts.sites_position == bp)
        j = index[0]
        assert h[j] == hb[j]
        assert h[j - 1] == ha[j - 1]

    def test_gap_left_missing(self):
        # An incomplete path shows up as MISSING rather than quietly reading as
        # the first allele. flat_group_ts asserts on this downstream; see
        # TestFlatGroupTs.test_missing_ancestral_allele_rejected.
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        h = si.path_haplotype(ts, [si.PathSegment(0, 10, a), si.PathSegment(20, L, b)])
        gap = (ts.sites_position >= 10) & (ts.sites_position < 20)
        assert np.all(h[gap] == si.MISSING)
        assert not np.any(h[~gap] == si.MISSING)
        with pytest.raises(AssertionError):
            si.flat_group_ts(ts, [], h)

    def test_uncovered_tail_missing(self):
        ts = self.base_ts
        h = si.path_haplotype(ts, [si.PathSegment(0, 10, 1)])
        assert np.all(h[ts.sites_position >= 10] == si.MISSING)

    @pytest.mark.parametrize("bp", [1, 10, 16, 30])
    def test_same_parent_either_side(self, bp):
        # A path that returns to the same parent must reproduce that parent's
        # haplotype exactly, exercising the duplicate-node dedupe.
        ts = self.base_ts
        L = ts.sequence_length
        path = [si.PathSegment(0, bp, 1), si.PathSegment(bp, L, 1)]
        nt.assert_array_equal(
            si.path_haplotype(ts, path), si.node_haplotypes(ts, [1])[0]
        )

    def test_three_segments_returning_to_first_parent(self):
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        ha, hb = si.node_haplotypes(ts, [a, b])
        path = [
            si.PathSegment(0, 10, a),
            si.PathSegment(10, 20, b),
            si.PathSegment(20, L, a),
        ]
        h = si.path_haplotype(ts, path)
        pos = ts.sites_position
        middle = (pos >= 10) & (pos < 20)
        nt.assert_array_equal(h[middle], hb[middle])
        nt.assert_array_equal(h[~middle], ha[~middle])

    def test_overlapping_segments_later_wins(self):
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        path = [si.PathSegment(0, L, a), si.PathSegment(0, L, b)]
        nt.assert_array_equal(
            si.path_haplotype(ts, path), si.node_haplotypes(ts, [b])[0]
        )

    def test_zero_width_segment_contributes_nothing(self):
        ts, a, b = self.two_parent_ts()
        L = ts.sequence_length
        path = [si.PathSegment(0, L, a), si.PathSegment(10, 10, b)]
        nt.assert_array_equal(
            si.path_haplotype(ts, path), si.node_haplotypes(ts, [a])[0]
        )

    def test_length_is_num_sites(self):
        ts = self.base_ts
        for path in [
            [si.PathSegment(0, ts.sequence_length, 1)],
            [si.PathSegment(0, 5, 1)],
        ]:
            assert len(si.path_haplotype(ts, path)) == ts.num_sites

    def test_empty_path_rejected(self):
        # An empty path never comes out of the HMM; this documents that it is
        # not a supported input.
        with pytest.raises(IndexError):
            si.path_haplotype(self.base_ts, [])


class TestReferenceHaplotype:
    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"

    @property
    def base_ts(self):
        return si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )

    def test_encoding(self):
        ts = self.base_ts
        h = si.reference_haplotype(ts)
        assert len(h) == ts.num_sites
        assert "".join(core.IUPAC_ALLELES[j] for j in h) == self.reference

    def test_agrees_with_reference_node_haplotype(self):
        # Node 1 is the reference node and carries no mutations, so the two
        # routes to the ancestral states must agree.
        ts = self.base_ts
        assert ts.nodes_flags[1] & core.NODE_IS_REFERENCE > 0
        nt.assert_array_equal(si.reference_haplotype(ts), si.node_haplotypes(ts, [1])[0])

    def test_returns_fresh_array(self):
        ts = self.base_ts
        h = si.reference_haplotype(ts)
        h[0] = si.MISSING
        assert si.reference_haplotype(ts)[0] != si.MISSING

    def test_unknown_ancestral_state_is_missing(self):
        # N maps to MISSING here, where node_haplotypes raises instead.
        tables = self.base_ts.dump_tables()
        sites = tables.sites.copy()
        tables.sites.clear()
        for j, site in enumerate(sites):
            tables.sites.append(site.replace(ancestral_state="N") if j == 0 else site)
        ts = tables.tree_sequence()
        assert si.reference_haplotype(ts)[0] == si.MISSING


class TestSeedGroupAttachment:
    """
    A seed group's local tree must be inferred against the haplotype of the node
    its ancestor matched to, not against the reference, because attach_tree hangs
    the group's root children directly off that node.
    """

    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"
    # The day-one sample the group's ancestor will match to. It shares three
    # mutations with the group, and has a fourth at position 12 where the group
    # keeps the reference allele.
    parent = {4: "T", 8: "A", 16: "C", 12: "G"}
    # Two seeds, sharing the parent's other three mutations plus one private one.
    seeds = {
        "s0": {4: "T", 8: "A", 16: "C", 20: "A"},
        "s1": {4: "T", 8: "A", 16: "C", 24: "T"},
    }

    def alignment(self, mutations):
        h = list(self.reference)
        for pos, base in mutations.items():
            assert h[pos] != base
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def build(self, tmp_path):
        alignments = {"p": self.alignment(self.parent)}
        for name, mutations in self.seeds.items():
            alignments[name] = self.alignment(mutations)
        ds = sc2ts.dataset.tmp_dataset(
            tmp_path / "ds.zarr",
            alignments,
            date=["2020-01-01", "2020-01-02", "2020-01-02"],
            contig_id="chr_test",
        )
        base_ts = si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        base_path = tmp_path / "base.ts"
        base_ts.dump(base_path)
        match_db = si.MatchDb.initialise(tmp_path / "match.db")
        for date in ["2020-01-01", "2020-01-02"]:
            ts = si.extend(
                dataset=ds.path,
                base_ts=str(base_path),
                date=date,
                match_db=str(match_db.path),
                min_group_size=1,
                seed_groups=[list(self.seeds)],
            )
            ts.dump(base_path)
        return ts, alignments

    def test_seed_haplotypes_are_preserved(self, tmp_path):
        ts, alignments = self.build(tmp_path)
        strains = ts.metadata["sc2ts"]["samples_strain"]
        # Inferring the group's tree against the reference instead would leave
        # position 12 out of the flat tree entirely, so both seeds would silently
        # inherit the parent's allele there.
        for name in self.seeds:
            u = ts.samples()[strains.index(name)]
            nt.assert_array_equal(si.node_haplotypes(ts, [u])[0], alignments[name])

    def test_group_matched_to_parent_sample(self, tmp_path):
        ts, _ = self.build(tmp_path)
        strains = ts.metadata["sc2ts"]["samples_strain"]
        # The ancestor is one mutation from p and three from the reference, so
        # the group must match p rather than the root. Assert on the match rather
        # than the final topology, which push_up_reversions rearranges: the
        # group's G13T is an immediate reversion of p's T13G.
        p = ts.samples()[strains.index("p")]
        for name in self.seeds:
            u = ts.samples()[strains.index(name)]
            path = ts.node(u).metadata["sc2ts"]["hmm_match"]["path"]
            assert path[0]["parent"] == p

    def test_members_share_the_ancestor_hmm_match(self, tmp_path):
        ts, _ = self.build(tmp_path)
        strains = ts.metadata["sc2ts"]["samples_strain"]
        matches = []
        for name in self.seeds:
            u = ts.samples()[strains.index(name)]
            hmm_match = ts.node(u).metadata["sc2ts"]["hmm_match"]
            # The ancestor is a clean match to p, so no recombination here.
            assert len(hmm_match["path"]) == 1
            matches.append(hmm_match)
        # The stored match is the one that placed the group, so every member
        # reports the same thing.
        assert matches[0] == matches[1]


class TestSeedSameDayVisibility:
    """
    A seed inserted on day D is not a copying target for the ordinary samples
    processed on D, even though its node time is exactly zero rather than
    negative, so detach_future_nodes never touches it.

    Two independent reasons, both in _extend: the day's ordinary samples are
    matched against base_ts, the day D-1 ARG (inference.py:774), and seeds are
    appended to ts only afterwards (inference.py:805). The seed group's own
    root is matched against that same base_ts, so seeds and ordinary samples
    see an identical set of copying targets on the day. A seed becomes
    copyable on the next processed date, exactly as an ordinary sample added
    on a given day is only copied from on the following day.
    """

    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"
    # The shared haplotype: two mutations away from the reference, so a sample
    # falling back to the reference is clearly distinguishable from one
    # copying off the seed.
    mutations = {4: "T", 8: "A"}

    def alignment(self):
        h = list(self.reference)
        for pos, base in self.mutations.items():
            assert h[pos] != base
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def build(self, tmp_path, strain_dates):
        # Every strain gets the same alignment, so any of them would be an
        # exact match to any other if it were available to copy from.
        alignments = {name: self.alignment() for name in strain_dates}
        ds = sc2ts.dataset.tmp_dataset(
            tmp_path / "ds.zarr",
            alignments,
            date=list(strain_dates.values()),
            contig_id="chr_test",
        )
        base_ts = si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        base_path = tmp_path / "base.ts"
        base_ts.dump(base_path)
        match_db = si.MatchDb.initialise(tmp_path / "match.db")
        for date in sorted(set(strain_dates.values())):
            ts = si.extend(
                dataset=ds.path,
                base_ts=str(base_path),
                date=date,
                match_db=str(match_db.path),
                min_group_size=1,
                seed_groups=[["A"]],
            )
            ts.dump(base_path)
        return ts

    def node_for(self, ts, strain):
        strains = ts.metadata["sc2ts"]["samples_strain"]
        if strain not in strains:
            return None
        return ts.samples()[strains.index(strain)]

    def test_same_day_sample_does_not_match_seed(self, tmp_path):
        ts = self.build(tmp_path, {"A": "2020-01-01", "B": "2020-01-01"})
        strains = ts.metadata["sc2ts"]["samples_strain"]
        # B goes into the ARG as its own sample rather than being absorbed as
        # an exact match of the identical seed.
        assert "A" in strains
        assert "B" in strains
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["node"] == {}
        a = self.node_for(ts, "A")
        b = self.node_for(ts, "B")
        # The seed is present at time zero, not in the future, so nothing about
        # detach_future_nodes is keeping B away from it.
        assert ts.nodes_time[a] == 0
        assert ts.nodes_flags[a] & sc2ts.NODE_IS_UNCONDITIONALLY_INCLUDED > 0
        hmm_match = ts.node(b).metadata["sc2ts"]["hmm_match"]
        parents = [seg["parent"] for seg in hmm_match["path"]]
        # B fell back to the reference and carries both mutations itself,
        # rather than copying them from the identical seed.
        assert a not in parents
        assert parents == [1]
        assert len(hmm_match["mutations"]) == len(self.mutations)

    def test_next_day_sample_exact_matches_seed(self, tmp_path):
        # The complement of the test above: without it, "B did not match A"
        # would be indistinguishable from matching being broken. Note B is
        # deliberately absent here, because A and B coalesce and a later
        # sample would then match their shared parent rather than A itself.
        ts = self.build(tmp_path, {"A": "2020-01-01", "C": "2020-01-02"})
        a = self.node_for(ts, "A")
        assert a is not None
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["node"] == {
            str(a): 1
        }
        # An exact match is counted, not inserted as a sample of its own.
        assert self.node_for(ts, "C") is None


class TestSeedGroupRecombinantAttachment:
    """
    A seed group whose inferred ancestor matches a recombinant path is attached
    across the whole path, and its local tree is inferred against the mosaic of
    the parents rather than either one of them.
    """

    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT"
    # Two day-one samples, differing from each other only at the two ends.
    left_parent = {2: "T", 5: "A", 6: "A"}
    right_parent = {22: "A", 26: "T", 27: "A"}
    # The seeds take the left parent's alleles on the left and the right
    # parent's on the right, plus one private mutation each. Their inferred
    # ancestor is thus three mutations from either parent on its own, but a
    # clean two-segment match: at num_mismatches=2 recombination wins.
    ancestor = {**left_parent, **right_parent}
    seeds = {
        "s0": {**ancestor, 10: "A"},
        "s1": {**ancestor, 14: "A"},
    }

    def alignment(self, mutations):
        h = list(self.reference)
        for pos, base in mutations.items():
            assert h[pos] != base
            h[pos] = base
        return jit.encode_alleles(np.array(h))

    def build(self, tmp_path):
        alignments = {
            "pL": self.alignment(self.left_parent),
            "pR": self.alignment(self.right_parent),
        }
        for name, mutations in self.seeds.items():
            alignments[name] = self.alignment(mutations)
        ds = sc2ts.dataset.tmp_dataset(
            tmp_path / "ds.zarr",
            alignments,
            date=["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"],
            contig_id="chr_test",
        )
        base_ts = si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        base_path = tmp_path / "base.ts"
        base_ts.dump(base_path)
        match_db = si.MatchDb.initialise(tmp_path / "match.db")
        for date in ["2020-01-01", "2020-01-02"]:
            ts = si.extend(
                dataset=ds.path,
                base_ts=str(base_path),
                date=date,
                match_db=str(match_db.path),
                min_group_size=1,
                num_mismatches=2,
                seed_groups=[list(self.seeds)],
            )
            ts.dump(base_path)
        return ts, alignments

    def nodes(self, ts):
        strains = ts.metadata["sc2ts"]["samples_strain"]
        return {
            name: ts.samples()[strains.index(name)] for name in ["pL", "pR", *self.seeds]
        }

    def test_group_matched_to_recombinant_path(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        matches = []
        for name in self.seeds:
            hmm_match = ts.node(nodes[name]).metadata["sc2ts"]["hmm_match"]
            path = hmm_match["path"]
            assert len(path) == 2
            assert path[0]["parent"] == nodes["pL"]
            assert path[1]["parent"] == nodes["pR"]
            # The whole path is covered, and the breakpoint falls between the
            # parents' two blocks of differences.
            assert path[0]["left"] == 0
            assert path[1]["right"] == ts.sequence_length
            assert path[0]["right"] == path[1]["left"]
            assert 7 < path[0]["right"] <= 23
            matches.append(hmm_match)
        # Every member reports the match that placed the group.
        assert matches[0] == matches[1]

    def test_breakpoint_intervals_recorded(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        for name in self.seeds:
            md = ts.node(nodes[name]).metadata["sc2ts"]
            # The members share the ancestor's match, so they share its
            # characterisation too. Without it this key would be missing, or
            # present but empty.
            (interval,) = md["breakpoint_intervals"]
            # Site 6 is the last site where pL is derived and site 22 the first
            # where pR is; sites are at 1-based positions.
            assert interval == [8, 23]

    def test_group_root_is_flagged_recombinant(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        tree = ts.first()
        parents = {tree.parent(nodes[name]) for name in self.seeds}
        assert len(parents) == 1
        root = parents.pop()
        assert root not in nodes.values()
        assert ts.nodes_flags[root] & sc2ts.NODE_IS_RECOMBINANT > 0
        # The group hangs off both parents, one segment each.
        edges = sorted((e for e in ts.edges() if e.child == root), key=lambda e: e.left)
        assert len(edges) == 2
        assert edges[0].parent == nodes["pL"]
        assert edges[1].parent == nodes["pR"]
        assert edges[0].left == 0
        assert edges[0].right == edges[1].left
        assert edges[1].right == ts.sequence_length

    def test_seed_haplotypes_are_preserved(self, tmp_path):
        ts, alignments = self.build(tmp_path)
        nodes = self.nodes(ts)
        for name in self.seeds:
            nt.assert_array_equal(
                si.node_haplotypes(ts, [nodes[name]])[0], alignments[name]
            )

    def test_group_carries_only_its_private_mutations(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        tree = ts.first()
        group_nodes = {nodes[name] for name in self.seeds}
        group_nodes.add(tree.parent(nodes["s0"]))
        # Inferring the group's tree against either parent alone would leave the
        # other parent's three alleles out of the mosaic, and the group would
        # re-derive them below the recombination point. Only the two private
        # mutations belong here; sites are at 1-based positions.
        positions = sorted(
            ts.site(mut.site).position
            for mut in ts.mutations()
            if mut.node in group_nodes
        )
        assert positions == [11, 15]


class TestSeedGroupDivergentLineages:
    """
    Three widely diverged lineages, each a pair of samples differing by a single
    private mutation, seeded as one group with missing runs interspersed.

    The whole group goes into the ARG as one local tree: a group root carrying
    the mutations all six share, one node per lineage carrying that lineage's
    mutations, and each pair a cherry below it. A missing allele must be imputed
    from the sample's place in that tree rather than from the haplotype the
    group matched to, which here is the reference.
    """

    # 60bp, so sites sit at 1-based positions 1..60. As in the classes above,
    # the dicts below are keyed by 0-based index into the reference string, and
    # the genome position of index i is i + 1.
    reference = "AAAACCCCGGGGTTTTAAAACCCCGGGGTT" * 2

    # Carried by all six, so they end up on the group's root node.
    shared = {2: "G", 6: "T", 10: "A"}
    # Four mutations each, and no overlap between them: the lineages are far
    # enough apart that neighbour joining recovers the pairs regardless of which
    # alleles the missing runs take out.
    lineages = {
        "a": {13: "A", 16: "C", 20: "G", 23: "T"},
        "b": {26: "C", 29: "G", 32: "T", 35: "A"},
        "c": {38: "A", 41: "T", 44: "C", 47: "G"},
    }
    # The two members of a pair differ by exactly this one mutation.
    private = {"a1": {51: "A"}, "b1": {54: "T"}, "c1": {57: "C"}}
    seeds = ["a0", "a1", "b0", "b1", "c0", "c1"]

    # Missing runs, of the shape an amplicon dropout leaves behind. Each covers
    # at least one variable site. Index 30 is invariant and missing in every
    # member, so the group's ancestor is unknown there.
    missing_runs = {
        "a0": [(15, 19), (30, 31)],  # 16, lineage a: derived
        "a1": [(2, 5), (30, 31)],  # 2, shared: derived
        "b0": [(19, 22), (30, 31)],  # 20, lineage a: reference for b0
        "b1": [(5, 8), (30, 31)],  # 6, shared: derived
        "c0": [(43, 46), (30, 31)],  # 44, lineage c: derived
        "c1": [(12, 15), (40, 43), (30, 31)],  # 13 reference for c1; 41 derived
    }

    def mutations(self, name):
        muts = {**self.shared, **self.lineages[name[0]]}
        muts.update(self.private.get(name, {}))
        return muts

    def alignment(self, name, mask):
        h = list(self.reference)
        for pos, base in self.mutations(name).items():
            assert h[pos] != base
            h[pos] = base
        if mask:
            for start, stop in self.missing_runs[name]:
                for j in range(start, stop):
                    h[j] = "N"
        return jit.encode_alleles(np.array(h))

    def build(self, tmp_path):
        """
        Return (ts, true_alignments), where true_alignments are the haplotypes
        before masking. The ARG has no missing data in it, so it is the
        unmasked haplotypes that the inference has to recover.
        """
        alignments = {name: self.alignment(name, True) for name in self.seeds}
        true_alignments = {name: self.alignment(name, False) for name in self.seeds}
        ds = sc2ts.dataset.tmp_dataset(
            tmp_path / "ds.zarr",
            alignments,
            date="2020-01-01",
            contig_id="chr_test",
        )
        base_ts = si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        base_ts.dump(tmp_path / "base.ts")
        si.MatchDb.initialise(tmp_path / "match.db")
        ts = si.extend(
            dataset=ds.path,
            base_ts=str(tmp_path / "base.ts"),
            date="2020-01-01",
            match_db=str(tmp_path / "match.db"),
            min_group_size=1,
            num_threads=0,
            seed_groups=[self.seeds],
        )
        return ts, true_alignments

    def nodes(self, ts):
        strains = ts.metadata["sc2ts"]["samples_strain"]
        return {name: ts.samples()[strains.index(name)] for name in self.seeds}

    def pair_nodes(self, ts):
        """
        Return the mapping of lineage name to the MRCA of that lineage's pair.
        """
        nodes = self.nodes(ts)
        tree = ts.first()
        return {name: tree.parent(nodes[f"{name}0"]) for name in self.lineages}

    def group_root(self, ts):
        tree = ts.first()
        (root,) = {tree.parent(u) for u in self.pair_nodes(ts).values()}
        return root

    def mutations_on(self, ts, node):
        return sorted(
            (int(ts.sites_position[mut.site]), mut.derived_state)
            for mut in ts.mutations()
            if mut.node == node
        )

    def test_dimensions(self, tmp_path):
        ts, _ = self.build(tmp_path)
        assert ts.sequence_length == len(self.reference) + 1
        assert ts.num_sites == len(self.reference)
        assert ts.num_samples == len(self.seeds)
        assert ts.num_trees == 1
        # Two nodes from initial_ts, the group root, three lineage nodes and
        # the six seeds. Nothing else was needed to explain the data.
        assert ts.num_nodes == 12
        for site in ts.sites():
            assert site.ancestral_state == self.reference[int(site.position) - 1]

    def test_haplotypes_recover_the_truth(self, tmp_path):
        ts, true_alignments = self.build(tmp_path)
        nodes = self.nodes(ts)
        # Every sample reads back as its unmasked haplotype: the ARG has no
        # missing data in it, so each missing allele has been imputed, and it
        # has to be imputed from the group's own tree.
        for name in self.seeds:
            nt.assert_array_equal(
                si.node_haplotypes(ts, [nodes[name]])[0], true_alignments[name]
            )

    @pytest.mark.parametrize(
        ["name", "index"],
        [
            ("a0", 16),  # lineage a's allele, from the pair's other member
            ("c0", 44),  # likewise for lineage c
            ("c1", 41),
            ("a1", 2),  # a shared allele, from the group root
            ("b1", 6),
        ],
    )
    def test_missing_site_takes_the_derived_allele(self, tmp_path, name, index):
        # The sharp version of the test above. flat_group_ts records a missing
        # allele as the absence of a mutation, so it reads as the ancestral
        # state; without group_missing_mask parsimony has to reproduce that and
        # the sample silently ends up on the reference allele here.
        ts, true_alignments = self.build(tmp_path)
        u = self.nodes(ts)[name]
        derived = self.mutations(name)[index]
        assert self.reference[index] != derived
        assert core.IUPAC_ALLELES[si.node_haplotypes(ts, [u])[0][index]] == derived

    @pytest.mark.parametrize(["name", "index"], [("b0", 20), ("c1", 13)])
    def test_missing_site_keeps_the_reference_allele(self, tmp_path, name, index):
        # The other direction: these samples are missing at a site where a
        # *different* lineage is derived, so imputing from their own lineage has
        # to leave them on the reference allele.
        ts, _ = self.build(tmp_path)
        u = self.nodes(ts)[name]
        assert index not in self.mutations(name)
        allele = core.IUPAC_ALLELES[si.node_haplotypes(ts, [u])[0][index]]
        assert allele == self.reference[index]

    def test_no_reversions(self, tmp_path):
        ts, _ = self.build(tmp_path)
        # A missing allele read as the ancestral state shows up as a reversion
        # pinned onto the masked sample's own branch. There is nothing here
        # that needs a mutation twice, so there should be none at all.
        assert np.all(ts.mutations_parent == tskit.NULL)

    def test_mutations(self, tmp_path):
        ts, _ = self.build(tmp_path)
        # Exactly the planted mutations, each appearing once: three shared,
        # four per lineage, and one private per pair.
        expected = sorted(
            [(pos + 1, base) for pos, base in self.shared.items()]
            + [
                (pos + 1, base)
                for muts in self.lineages.values()
                for pos, base in muts.items()
            ]
            + [
                (pos + 1, base)
                for muts in self.private.values()
                for pos, base in muts.items()
            ]
        )
        assert len(expected) == 18
        observed = sorted(
            (int(ts.sites_position[mut.site]), mut.derived_state)
            for mut in ts.mutations()
        )
        assert observed == expected

    def test_pairs_form_cherries(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        tree = ts.first()
        pair_nodes = self.pair_nodes(ts)
        # Each pair hangs off its own lineage node, and nothing else does.
        assert len(set(pair_nodes.values())) == len(self.lineages)
        for name, mrca in pair_nodes.items():
            assert tree.parent(nodes[f"{name}1"]) == mrca
            assert set(tree.children(mrca)) == {nodes[f"{name}0"], nodes[f"{name}1"]}

    def test_lineage_nodes_carry_lineage_mutations(self, tmp_path):
        ts, _ = self.build(tmp_path)
        for name, mrca in self.pair_nodes(ts).items():
            expected = sorted(
                (pos + 1, base) for pos, base in self.lineages[name].items()
            )
            assert self.mutations_on(ts, mrca) == expected

    def test_private_mutations_on_the_right_leaves(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        for name in self.seeds:
            expected = sorted(
                (pos + 1, base) for pos, base in self.private.get(name, {}).items()
            )
            assert self.mutations_on(ts, nodes[name]) == expected

    def test_group_root(self, tmp_path):
        ts, _ = self.build(tmp_path)
        tree = ts.first()
        root = self.group_root(ts)
        assert root not in self.nodes(ts).values()
        # The mutations every member shares sit here rather than being repeated
        # on each lineage.
        assert self.mutations_on(ts, root) == sorted(
            (pos + 1, base) for pos, base in self.shared.items()
        )
        # The ancestor is a clean match to the reference node, so the group
        # hangs off it by one edge spanning the whole sequence.
        assert ts.nodes_flags[root] & sc2ts.NODE_IS_RECOMBINANT == 0
        assert ts.nodes_flags[tree.parent(root)] & sc2ts.NODE_IS_REFERENCE > 0
        edges = [e for e in ts.edges() if e.child == root]
        assert len(edges) == 1
        assert (edges[0].left, edges[0].right) == (0, ts.sequence_length)

    def test_group_is_one_tree(self, tmp_path):
        ts, _ = self.build(tmp_path)
        nodes = self.nodes(ts)
        internal = [*self.pair_nodes(ts).values(), self.group_root(ts)]
        group_ids = {
            ts.node(u).metadata["sc2ts"]["group_id"]
            for u in [*nodes.values(), *internal]
        }
        assert len(group_ids) == 1
        for u in nodes.values():
            assert ts.nodes_flags[u] & sc2ts.NODE_IS_UNCONDITIONALLY_INCLUDED > 0
            # Inserted on their own date, so no "future" times here.
            assert ts.nodes_time[u] == 0
        # The internal nodes are stacked just above the samples in postorder.
        assert sorted(ts.nodes_time[internal]) == pytest.approx(
            [1e-6, 2e-6, 3e-6, 4e-6][: len(internal)]
        )

    def test_members_share_the_ancestor_hmm_match(self, tmp_path):
        ts, _ = self.build(tmp_path)
        tree = ts.first()
        reference_node = tree.parent(self.group_root(ts))
        matches = []
        for name, u in self.nodes(ts).items():
            hmm_match = ts.node(u).metadata["sc2ts"]["hmm_match"]
            # Nothing to recombine with in an ARG holding only the reference.
            assert len(hmm_match["path"]) == 1
            assert hmm_match["path"][0]["parent"] == reference_node
            matches.append(hmm_match)
        # Every member reports the match that placed the group.
        assert all(match == matches[0] for match in matches)

    def test_all_missing_site(self, tmp_path):
        ts, _ = self.build(tmp_path)
        # Index 30 is invariant and missing in every member, so there is
        # nothing to place there and the samples read as the reference.
        (site,) = [s for s in ts.sites() if int(s.position) == 31]
        assert len(site.mutations) == 0
        assert site.metadata["sc2ts"]["missing_samples"] == len(self.seeds)

    def test_ancestor_is_unknown_at_the_all_missing_site(self, tmp_path):
        # The group's ancestor is matched with MISSING at index 30 so that the
        # HMM ignores it, rather than asserting the reference allele there.
        base_ts = si.initial_ts(
            reference_sequence="X" + self.reference,
            reference_id="chr_test",
            reference_date="2019-01-01",
        )
        samples = [
            si.Sample(name, haplotype=self.alignment(name, True)) for name in self.seeds
        ]
        root = si.infer_seed_group_root(
            base_ts, samples, si.reference_haplotype(base_ts)
        )
        assert root[30] == si.MISSING
        # Everywhere else it is the reference plus the shared mutations, which
        # a1 and b1 are masked at: partial missingness must not lose them.
        assert set(np.where(root != si.reference_haplotype(base_ts))[0]) == {
            *self.shared,
            30,
        }

    def test_site_missing_sample_counts(self, tmp_path):
        ts, _ = self.build(tmp_path)
        expected = {}
        for name in self.seeds:
            for start, stop in self.missing_runs[name]:
                for j in range(start, stop):
                    expected[j + 1] = expected.get(j + 1, 0) + 1
        observed = {
            int(site.position): site.metadata["sc2ts"]["missing_samples"]
            for site in ts.sites()
            if site.metadata["sc2ts"]["missing_samples"] > 0
        }
        assert observed == expected

    def test_num_missing_sites_metadata(self, tmp_path):
        ts, _ = self.build(tmp_path)
        for name, u in self.nodes(ts).items():
            expected = sum(stop - start for start, stop in self.missing_runs[name])
            assert ts.node(u).metadata["sc2ts"]["num_missing_sites"] == expected


class TestSeedGroup:
    def example(self):
        samples = [si.Sample("a"), si.Sample("b")]
        group = si.SeedGroup(strains=("a", "b"), date="2021-01-01")
        group.samples = samples
        group.flat_ts = tskit.Tree.generate_star(2, span=10).tree_sequence
        group.root = si.Sample("seed_root")
        group.root.hmm_match = si.HmmMatch([si.PathSegment(0, 10, 3)], [])
        return group

    def test_specification_only(self):
        group = si.SeedGroup(strains=("a", "b"), date="2021-01-01")
        assert group.strains == ("a", "b")
        assert group.date == "2021-01-01"
        assert group.samples is None
        assert group.flat_ts is None
        assert group.root is None
        assert len(group) == 2

    def test_summary(self):
        group = si.SeedGroup(strains=("a", "b"), date="2021-01-01")
        summary = group.summary()
        assert "2021-01-01" in summary
        assert "a" in summary
        assert "b" in summary

    def test_path_from_root_match(self):
        group = self.example()
        assert group.path == (si.PathSegment(0, 10, 3),)

    def test_sample_group(self):
        group = self.example()
        sample_group = group.sample_group()
        assert sample_group.samples is group.samples
        assert sample_group.path == group.path
        assert sample_group.immediate_reversions == ()
        assert sample_group.flat_ts is group.flat_ts

    def test_sample_hash_matches_sample_group(self):
        # The group ID goes into node metadata, so the two classes must agree.
        group = self.example()
        assert group.sample_hash == si.sample_group_id(["a", "b"])
        assert group.sample_hash == group.sample_group().sample_hash

    def test_sample_hash_independent_of_order(self):
        assert si.sample_group_id(["a", "b"]) == si.sample_group_id(["b", "a"])


class TestRealData:
    dates = [
        "2020-01-01",
        "2020-01-19",
        "2020-01-24",
        "2020-01-25",
        "2020-01-28",
        "2020-01-29",
        "2020-01-30",
        "2020-01-31",
        "2020-02-01",
        "2020-02-02",
        "2020-02-03",
        "2020-02-04",
        "2020-02-05",
        "2020-02-06",
        "2020-02-07",
        "2020-02-08",
        "2020-02-09",
        "2020-02-10",
        "2020-02-11",
        "2020-02-13",
        "2020-02-15",
    ]

    def test_first_day(self, tmp_path, fx_ts_map, fx_dataset):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map[self.dates[0]],
            date="2020-01-19",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        # 25.00┊ 0 ┊
        #      ┊ ┃ ┊
        # 24.00┊ 1 ┊
        #      ┊ ┃ ┊
        # 0.00 ┊ 2 ┊
        #     0 29904
        assert ts.num_trees == 1
        assert ts.num_nodes == 3
        assert ts.num_samples == 1
        assert ts.num_mutations == 3
        assert list(ts.nodes_time) == [25, 24, 0]
        assert ts.metadata["sc2ts"]["date"] == "2020-01-19"
        assert ts.metadata["sc2ts"]["samples_strain"] == ["SRR11772659"]
        assert list(ts.samples()) == [2]
        assert ts.node(1).metadata["strain"] == "Wuhan/Hu-1/2019"
        assert ts.node(2).metadata["strain"] == "SRR11772659"
        assert list(ts.mutations_node) == [2, 2, 2]
        assert list(ts.mutations_time) == [0, 0, 0]
        assert list(ts.sites_position[ts.mutations_site]) == [8782, 18060, 28144]
        sc2ts_md = ts.node(2).metadata["sc2ts"]
        hmm_md = sc2ts_md["hmm_match"]
        assert len(hmm_md["mutations"]) == 3
        for mut_md, mut in zip(hmm_md["mutations"], ts.mutations()):
            assert mut_md["derived_state"] == mut.derived_state
            assert mut_md["site_position"] == ts.sites_position[mut.site]
            assert mut_md["inherited_state"] == ts.site(mut.site).ancestral_state
        assert hmm_md["path"] == [{"left": 0, "parent": 1, "right": 29904}]
        assert sc2ts_md["num_missing_sites"] == 121
        assert sc2ts_md["alignment_composition"] == {
            "A": 8893,
            "C": 5471,
            "G": 5849,
            "T": 9564,
            "N": 121,
        }
        assert sum(sc2ts_md["alignment_composition"].values()) == ts.num_sites
        ts.tables.assert_equals(fx_ts_map["2020-01-19"].tables, ignore_provenance=True)

    def test_2020_01_25(self, tmp_path, fx_ts_map, fx_dataset):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-01-24"],
            date="2020-01-25",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        assert ts.num_samples == 4
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["pango"] == {
            "B": 2
        }
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["node"] == {
            "5": 2
        }
        ts.tables.assert_equals(fx_ts_map["2020-01-25"].tables, ignore_provenance=True)

    def test_using_collection_date(self, tmp_path, fx_ts_map, fx_dataset):

        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map[self.dates[0]],
            date="2020-06-16",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            date_field="Collection_date",
            hmm_cost_threshold=25,
        )
        assert ts.num_samples == 1
        # This has a hmm cost of 21
        assert ts.metadata["sc2ts"]["samples_strain"] == ["SRR15736313"]

    @pytest.mark.parametrize("num_threads", [0, 1, 3, 10])
    def test_2020_02_02(self, tmp_path, fx_ts_map, fx_dataset, num_threads):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            num_threads=num_threads,
        )
        assert ts.num_samples == 21
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["pango"] == {
            "A": 2,
            "B": 2,
        }
        assert np.sum(ts.nodes_time[ts.samples()] == 0) == 4
        assert "SRR11597115" not in ts.metadata["sc2ts"]["samples_strain"]
        ts.tables.assert_equals(fx_ts_map["2020-02-02"].tables, ignore_provenance=True)

    def test_2020_02_02_seed_group(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
    ):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            seed_groups=[["SRR11597115"]],
        )
        assert ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["pango"] == {
            "A": 2,
            "B": 2,
        }
        assert "SRR11597115" in ts.metadata["sc2ts"]["samples_strain"]
        assert np.sum(ts.nodes_time[ts.samples()] == 0) == 5
        assert ts.num_samples == 22
        u = ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index("SRR11597115")]
        assert ts.nodes_flags[u] & tskit.NODE_IS_SAMPLE > 0
        assert ts.nodes_flags[u] & sc2ts.NODE_IS_UNCONDITIONALLY_INCLUDED > 0
        # The group's ancestor matches a single node here, so the seed hangs
        # off one parent edge spanning the full sequence.
        assert ts.nodes_flags[u] & sc2ts.NODE_IS_RECOMBINANT == 0
        edges = [e for e in ts.edges() if e.child == u]
        assert len(edges) == 1
        assert edges[0].left == 0
        assert edges[0].right == ts.sequence_length

    def test_seed_group_inserted_on_minimum_date(self, tmp_path, fx_ts_map, fx_dataset):
        # SRR11494548 is dated 2020-01-31 and SRR11597115 2020-02-02. As one
        # group they go in together on the minimum date, 2020-01-31, so the
        # later-dated member sits two days in the future at time -2.
        group = ["SRR11494548", "SRR11597115"]
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-01-30"],
            date="2020-01-31",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            seed_groups=[group],
        )
        strains = ts.metadata["sc2ts"]["samples_strain"]
        nodes = {}
        for strain in group:
            assert strain in strains
            u = ts.samples()[strains.index(strain)]
            nodes[strain] = u
            assert ts.nodes_flags[u] & sc2ts.NODE_IS_UNCONDITIONALLY_INCLUDED > 0
            assert ts.nodes_flags[u] & sc2ts.NODE_IS_RECOMBINANT == 0
        assert ts.nodes_time[nodes["SRR11494548"]] == 0
        assert ts.nodes_time[nodes["SRR11597115"]] == -2
        # Both members belong to the same sample group.
        group_ids = {ts.node(u).metadata["sc2ts"]["group_id"] for u in nodes.values()}
        assert len(group_ids) == 1

    def test_seed_group_attached_as_one_tree(self, tmp_path, fx_ts_map, fx_dataset):
        # The whole point of grouping: members that share an ancestor are hung
        # off a single internal node, and it is that node which gets placed
        # against the ARG. ERR4206180 (2020-02-09) and ERR4206593 (2020-02-13)
        # share five derived alleles, so their inferred ancestor is distinct
        # from both of them and from the reference.
        group = ["ERR4206180", "ERR4206593"]
        base_ts = fx_ts_map["2020-02-08"]
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=base_ts,
            date="2020-02-09",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            seed_groups=[group],
        )
        strains = ts.metadata["sc2ts"]["samples_strain"]
        nodes = [ts.samples()[strains.index(strain)] for strain in group]
        group_id = ts.node(nodes[0]).metadata["sc2ts"]["group_id"]
        assert ts.nodes_time[nodes[0]] == 0
        assert ts.nodes_time[nodes[1]] == -4

        tree = ts.first()
        parents = {tree.parent(u) for u in nodes}
        assert len(parents) == 1
        mrca = parents.pop()
        # The shared parent is an internal node belonging to the same group.
        assert mrca not in nodes
        assert ts.node(mrca).metadata["sc2ts"]["group_id"] == group_id
        # It hangs off the pre-existing ARG by a single full-span edge.
        edges = [e for e in ts.edges() if e.child == mrca]
        assert len(edges) == 1
        assert edges[0].left == 0
        assert edges[0].right == ts.sequence_length
        assert edges[0].parent < base_ts.num_nodes
        # The mutations separating the group's inferred root from its match sit
        # on that node, not on the individual members.
        assert np.sum(ts.mutations_node == mrca) > 0

    def test_two_seed_groups_stay_separate(self, tmp_path, fx_ts_map, fx_dataset):
        # Two independent single-strain groups on the same date must not be
        # merged into one group.
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            seed_groups=[["SRR11597115"], ["SRR11597190"]],
        )
        strains = ts.metadata["sc2ts"]["samples_strain"]
        group_ids = set()
        for strain in ["SRR11597115", "SRR11597190"]:
            assert strain in strains
            u = ts.samples()[strains.index(strain)]
            assert ts.nodes_flags[u] & sc2ts.NODE_IS_UNCONDITIONALLY_INCLUDED > 0
            group_ids.add(ts.node(u).metadata["sc2ts"]["group_id"])
        assert len(group_ids) == 2

    def test_seed_excluded_from_standard_pipeline(self, tmp_path, fx_ts_map, fx_dataset):
        # SRR11597190 is dated 2020-02-02 and is normally added on that date,
        # but here it belongs to a group whose date is 2020-01-31. The group is
        # therefore not inserted today, and the standard pipeline must not pick
        # its members up either, so this day adds one sample fewer than
        # test_2020_02_02 does.
        base_ts = fx_ts_map["2020-02-01"]
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=base_ts,
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            seed_groups=[["SRR11494548", "SRR11597190"]],
        )
        base_strains = base_ts.metadata["sc2ts"]["samples_strain"]
        strains = ts.metadata["sc2ts"]["samples_strain"]
        added = [strain for strain in strains if strain not in base_strains]
        assert "SRR11597190" not in added
        assert "SRR11494548" not in added
        assert ts.num_samples == 20
        assert np.sum(ts.nodes_time[ts.samples()] == 0) == 3

    def test_seed_group_evolves_over_days(self, tmp_path, fx_ts_map, fx_dataset):
        # Insert the group on its minimum date, then keep extending past the
        # later member's actual date. That member's time must rise by +1/day and
        # hit 0 on its actual date, exercising the low-level matcher against a
        # base_ts containing negative ("future") node times. It must also not be
        # re-added on its natural date.
        group = ["SRR11494548", "SRR11597115"]
        seed_groups = [group]
        base_path = tmp_path / "base.ts"
        fx_ts_map["2020-01-30"].dump(base_path)
        match_db = si.MatchDb.initialise(tmp_path / "match.db")
        expected_time = {
            "2020-01-31": -2,
            "2020-02-01": -1,
            "2020-02-02": 0,
            "2020-02-03": 1,
        }
        for date, expected in expected_time.items():
            ts = si.extend(
                dataset=fx_dataset.path,
                base_ts=base_path,
                date=date,
                match_db=match_db.path,
                seed_groups=seed_groups,
            )
            ts.dump(base_path)
            strains = ts.metadata["sc2ts"]["samples_strain"]
            # Each member is added exactly once, and never double-processed on
            # its natural date.
            for strain in group:
                assert strains.count(strain) == 1
            u = ts.samples()[strains.index("SRR11597115")]
            assert ts.nodes_time[u] == expected

    @pytest.mark.parametrize(
        "seed_groups",
        (
            [["SRR11597115"], ["NOSUCHSTRAIN"]],
            [["SRR11597115", "NOSUCHSTRAIN"]],
            [["NOSUCHSTRAIN"]],
        ),
    )
    def test_seed_missing_strain_raises(
        self, tmp_path, fx_ts_map, fx_dataset, seed_groups
    ):
        # A seed strain that isn't in the dataset is an error, whether it's on
        # its own or grouped with a strain that does exist.
        with pytest.raises(ValueError, match="not in dataset"):
            run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-01"],
                date="2020-02-02",
                match_db=si.MatchDb.initialise(tmp_path / "match.db"),
                seed_groups=seed_groups,
            )

    def test_seed_bare_string_raises(self, tmp_path, fx_ts_map, fx_dataset):
        # The old format (a bare strain ID) is no longer accepted.
        with pytest.raises(ValueError, match="must be a list of strain IDs"):
            run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-01"],
                date="2020-02-02",
                match_db=si.MatchDb.initialise(tmp_path / "match.db"),
                seed_groups=["SRR11597115"],
            )

    def test_2020_02_02_mutation_overlap(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
    ):
        base_ts = fx_ts_map["2020-02-01"]
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        assert ts.num_samples == 21
        node = ts.node(27)
        assert node.flags == sc2ts.NODE_IS_MUTATION_OVERLAP
        assert node.metadata == {
            "sc2ts": {
                "date_added": "2020-02-02",
                "mutations": ["C17373T"],
                "sibs": [11, 23],
            }
        }

    @pytest.mark.parametrize("max_samples", range(1, 6))
    def test_2020_02_02_max_samples(self, tmp_path, fx_ts_map, fx_dataset, max_samples):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            max_daily_samples=max_samples,
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        new_samples = min(4, max_samples)
        assert ts.num_samples == 17 + new_samples
        assert np.sum(ts.nodes_time[ts.samples()] == 0) == new_samples

    def test_2020_02_02_max_missing_sites(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
    ):
        max_missing_sites = 123
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            max_missing_sites=max_missing_sites,
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        new_samples = 2
        assert ts.num_samples == 17 + new_samples

        assert np.sum(ts.nodes_time[ts.samples()] == 0) == new_samples
        for u in ts.samples()[-new_samples:]:
            assert ts.node(u).metadata["sc2ts"]["num_missing_sites"] <= max_missing_sites

    @pytest.mark.parametrize(
        ["strain", "start", "length"],
        [("SRR11597164", 1547, 1), ("SRR11597190", 3951, 3)],
    )
    @pytest.mark.parametrize("deletions_as_missing", [True, False])
    def test_2020_02_02_deletion_sample(
        self,
        tmp_path,
        fx_dataset,
        fx_ts_map,
        strain,
        start,
        length,
        deletions_as_missing,
    ):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            deletions_as_missing=deletions_as_missing,
        )
        u = ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index(strain)]
        md = ts.node(u).metadata["sc2ts"]
        assert md["alignment_composition"]["-"] == length
        for j in range(length):
            site = ts.site(position=start + j)
            assert len(site.mutations) == 0 if deletions_as_missing else 1
            for mut in site.mutations:
                assert mut.node == u
                assert mut.derived_state == "-"
            # We pick the site up as somewhere with deletions regardless
            # of deletions_as_missing
            assert site.metadata["sc2ts"]["deletion_samples"] == 1

    @pytest.mark.parametrize("deletions_as_missing", [True, False])
    def test_2020_02_03_deletions_as_missing(
        self,
        tmp_path,
        fx_dataset,
        fx_ts_map,
        deletions_as_missing,
    ):
        base_ts = fx_ts_map["2020-02-02"]
        assert ord("-") in base_ts.tables.mutations.derived_state
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=base_ts,
            date="2020-02-03",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            deletions_as_missing=deletions_as_missing,
        )
        ts.tables.assert_equals(fx_ts_map["2020-02-03"].tables, ignore_provenance=True)

    @pytest.mark.parametrize(
        ["strain", "num_missing"], [("SRR11597164", 122), ("SRR11597114", 402)]
    )
    def test_2020_02_02_missing_sample(
        self,
        fx_ts_map,
        fx_dataset,
        strain,
        num_missing,
    ):
        a = fx_dataset.alignment[strain]
        a = sc2ts.mask_ambiguous(a)

        missing_positions = np.where(a == -1)[0] + 1
        assert len(missing_positions) == num_missing
        ts_prev = fx_ts_map["2020-02-01"]
        ts = fx_ts_map["2020-02-02"]
        u = ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index(strain)]
        md = ts.node(u).metadata["sc2ts"]
        assert md["num_missing_sites"] == num_missing
        for pos in missing_positions:
            site = ts.site(position=pos)
            site_prev = ts_prev.site(position=pos)
            assert (
                site.metadata["sc2ts"]["missing_samples"]
                > site_prev.metadata["sc2ts"]["missing_samples"]
            )

    @pytest.mark.parametrize("deletions_as_missing", [True, False])
    def test_2020_02_02_deletions_as_missing(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        deletions_as_missing,
    ):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-01"],
            date="2020-02-02",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
            deletions_as_missing=deletions_as_missing,
        )
        ti = debug.ArgInfo(ts, show_progress=False)
        expected = 0 if deletions_as_missing else 4
        assert np.sum(ti.mutations_derived_state == "-") == expected

    def test_2020_02_08(self, tmp_path, fx_ts_map, fx_dataset):
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-07"],
            date="2020-02-08",
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )

        # SRR11597163 has a reversion (4923, 'C')
        # Site ID 4923 has position 5025
        for node in ts.nodes():
            if node.is_sample() and node.metadata["strain"] == "SRR11597163":
                break
        assert node.metadata["strain"] == "SRR11597163"
        scmd = node.metadata["sc2ts"]
        # We have a mutation from a mismatch
        assert scmd["hmm_match"]["mutations"] == [
            {"derived_state": "C", "inherited_state": "T", "site_position": 5025}
        ]
        # But no mutations above the node itself.
        assert np.sum(ts.mutations_node == node.id) == 0

        tree = ts.first()
        rp_node = ts.node(tree.parent(node.id))
        assert rp_node.flags == sc2ts.NODE_IS_REVERSION_PUSH
        assert rp_node.metadata["sc2ts"] == {
            "date_added": "2020-02-08",
            # The mutation we tried to revert is the inverse
            "mutations": ["C5025T"],
        }
        ts.tables.assert_equals(fx_ts_map["2020-02-08"].tables, ignore_provenance=True)

        sib_sample = ts.node(tree.siblings(node.id)[0])
        assert sib_sample.metadata["strain"] == "SRR11597168"

        assert np.sum(ts.mutations_node == sib_sample.id) == 1
        mutation = ts.mutation(np.where(ts.mutations_node == sib_sample.id)[0][0])
        assert mutation.derived_state == "T"
        assert mutation.parent == -1

    def test_2020_02_14_all_matches(self, tmp_path, fx_ts_map, fx_dataset, fx_match_db):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-13"],
            date="2020-02-15",
            match_db=fx_match_db,
            # This should allow everything in
            min_root_mutations=0,
            min_group_size=1,
            min_different_dates=1,
        )
        retro_groups = ts.metadata["sc2ts"]["retro_groups"]
        # Everything in the match DB that isn't already a sample in the base ARG.
        assert len(retro_groups) == 4
        assert retro_groups[0] == {
            "dates": ["2020-01-29"],
            "depth": 1,
            "group_id": "92312b65f8ec1eaf12de8218db67e737",
            "num_mutations": 19,
            "num_nodes": 2,
            "num_recurrent_mutations": 0,
            "num_root_mutations": 0,
            "pango_lineages": ["A.5"],
            "strains": ["SRR15736313"],
            "date_added": "2020-02-15",
        }
        # 2020-02-15 has no samples of its own, so the retro query is the only
        # thing adding samples here. It must not re-add the samples that are
        # already in the base ARG.
        strains = ts.metadata["sc2ts"]["samples_strain"]
        assert len(set(strains)) == len(strains)

    def test_2020_02_14_allow_pango_lineages(
        self, tmp_path, fx_ts_map, fx_dataset, fx_match_db
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        ts = run_extend(
            dataset=fx_dataset,
            base_ts=fx_ts_map["2020-02-13"],
            date="2020-02-15",
            match_db=fx_match_db,
            min_root_mutations=0,
            min_group_size=1,
            min_different_dates=1,
            # The largest group here has 2 lineages, so this lets everything in
            max_pango_lineages=2,
        )
        retro_groups = ts.metadata["sc2ts"]["retro_groups"]
        assert len(retro_groups) == 4

    def test_2020_02_14_skip_pango_lineages(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        fx_match_db,
        caplog,
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        with caplog.at_level("DEBUG", logger="sc2ts.inference"):
            ts = run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-13"],
                date="2020-02-15",
                match_db=fx_match_db,
                min_root_mutations=0,
                min_group_size=1,
                min_different_dates=1,
                # Excludes the one group spanning the B and B.4 lineages
                max_pango_lineages=1,
            )
            retro_groups = ts.metadata["sc2ts"]["retro_groups"]
            assert len(retro_groups) == 3
            assert all(len(set(g["pango_lineages"])) == 1 for g in retro_groups)
            assert "Skipping num_pango_lineages=2 exceeds threshold" in caplog.text

    def test_2020_02_14_skip_recurrent(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        fx_match_db,
        caplog,
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        with caplog.at_level("DEBUG", logger="sc2ts.inference"):
            ts = run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-13"],
                date="2020-02-15",
                match_db=fx_match_db,
                # This should allow everything in but exclude on max_recurrent
                min_root_mutations=0,
                min_group_size=1,
                min_different_dates=1,
                max_recurrent_mutations=-1,
            )
            retro_groups = ts.metadata["sc2ts"]["retro_groups"]
            assert len(retro_groups) == 0
            assert "Skipping num_recurrent_mutations=0 exceeds threshold" in caplog.text

    def test_2020_02_14_skip_max_mutations(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        fx_match_db,
        caplog,
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        with caplog.at_level("DEBUG", logger="sc2ts.inference"):
            ts = run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-13"],
                date="2020-02-15",
                match_db=fx_match_db,
                min_root_mutations=0,
                min_group_size=1,
                min_different_dates=1,
                max_recurrent_mutations=100,
                # This should allow everything in but exclude on max_mtuations
                max_mutations_per_sample=-1,
            )
            retro_groups = ts.metadata["sc2ts"]["retro_groups"]
            assert len(retro_groups) == 0
            assert (
                "Skipping mean_mutations_per_sample=4.0 exceeds threshold" in caplog.text
            )

    def test_2020_02_14_skip_root_mutations(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        fx_match_db,
        caplog,
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        with caplog.at_level("DEBUG", logger="sc2ts.inference"):
            ts = run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-13"],
                date="2020-02-15",
                match_db=fx_match_db,
                # This should allow everything in but exclude on min_root_mutations
                min_root_mutations=100,
                min_group_size=1,
                min_different_dates=1,
            )
            retro_groups = ts.metadata["sc2ts"]["retro_groups"]
            assert len(retro_groups) == 0
            assert "Skipping root_mutations=0 < threshold" in caplog.text

    def test_2020_02_14_skip_group_size(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        fx_match_db,
        caplog,
    ):
        date = "2020-02-14"
        assert len(list(fx_dataset.metadata.samples_for_date(date))) == 0
        with caplog.at_level("DEBUG", logger="sc2ts.inference"):
            ts = run_extend(
                dataset=fx_dataset,
                base_ts=fx_ts_map["2020-02-13"],
                date="2020-02-15",
                match_db=fx_match_db,
                min_root_mutations=0,
                # This should allow everything in but exclude on group size
                min_group_size=100,
                min_different_dates=1,
            )
            retro_groups = ts.metadata["sc2ts"]["retro_groups"]
            assert len(retro_groups) == 0
            assert "Skipping size=" in caplog.text

    @pytest.mark.parametrize("date", dates)
    def test_date_metadata(self, fx_ts_map, date):
        ts = fx_ts_map[date]
        assert ts.metadata["sc2ts"]["date"] == date
        samples_strain = [ts.node(u).metadata["strain"] for u in ts.samples()]
        assert ts.metadata["sc2ts"]["samples_strain"] == samples_strain
        # print(ts.tables.mutations)
        # print(ts.draw_text())

    @pytest.mark.parametrize("date", dates)
    def test_date_validate(self, fx_ts_map, fx_dataset, date):
        ts = fx_ts_map[date]
        validation.validate(ts, fx_dataset)

    def test_mutation_type_metadata(self, fx_ts_map):
        ts = fx_ts_map[self.dates[-1]]
        for mutation in ts.mutations():
            md = mutation.metadata["sc2ts"]
            assert md["type"] in ["parsimony", "overlap"]

    def test_node_type_metadata(self, fx_ts_map):
        ts = fx_ts_map[self.dates[-1]]
        for node in list(ts.nodes())[2:]:
            md = node.metadata["sc2ts"]
            if node.is_sample():
                assert "hmm_match" in md

    @pytest.mark.parametrize("date", dates)
    def test_exact_match_count(self, fx_ts_map, date):
        ts = fx_ts_map[date]
        md = ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]
        nodes_num_exact_matches = md["node"]
        by_pango = md["pango"]
        total = sum(nodes_num_exact_matches.values())
        assert total == sum(by_pango.values())
        by_date = 0
        for d in ts.metadata["sc2ts"]["daily_stats"].values():
            date_count = 0
            for record in d["samples_processed"]:
                date_count += record["exact_matches"]
            by_date += date_count
        assert total == by_date
        if date == self.dates[-1]:
            assert total == 8

    @pytest.mark.parametrize(
        ["strain", "num_deletions"],
        [
            ("SRR11597190", 3),
            ("SRR11597164", 1),
            ("SRR11597218", 3),
        ],
    )
    def test_deletion_samples(self, fx_ts_map, strain, num_deletions):
        ts = fx_ts_map[self.dates[-1]]
        u = ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index(strain)]
        md = ts.node(u).metadata["sc2ts"]
        assert md["alignment_composition"]["-"] == num_deletions

    @pytest.mark.parametrize("position", [1547, 3951, 3952, 3953, 29749, 29750, 29751])
    def test_deletion_tracking(self, fx_ts_map, position):
        ts = fx_ts_map[self.dates[-1]]
        site = ts.site(position=position)
        assert site.metadata["sc2ts"]["deletion_samples"] == 1

    @pytest.mark.parametrize(
        ["gid", "date", "internal", "strains"],
        [
            (
                "0c36395a702379413ffc855f847873c6",
                "2020-01-24",
                1,
                ["SRR11397727", "SRR11397730"],
            ),
            (
                "9d00e2a016661caea4c2d9abf83375b8",
                "2020-01-30",
                1,
                ["SRR12162232", "SRR12162233", "SRR12162234", "SRR12162235"],
            ),
        ],
    )
    def test_group(self, fx_ts_map, gid, date, internal, strains):
        ts = fx_ts_map[self.dates[-1]]
        samples = []
        num_internal = 0
        got_strains = []
        for node in ts.nodes():
            md = node.metadata
            group = md["sc2ts"].get("group_id", None)
            if group == gid:
                # assert node.flags & sc2ts.NODE_IN_SAMPLE_GROUP > 0
                if node.is_sample():
                    got_strains.append(md["strain"])
                    assert md["date"] == date
                else:
                    assert md["sc2ts"]["date_added"] == date
                    num_internal += 1
        assert num_internal == internal
        assert got_strains == strains

    @pytest.mark.parametrize(
        ["date", "strain"],
        [
            (
                "2020-01-19",
                "SRR11772659",
            ),
            (
                "2020-02-08",
                "SRR11597163",
            ),
        ],
    )
    def test_singleton_group(self, fx_ts_map, date, strain):
        ts = fx_ts_map[date]
        u = ts.samples()[ts.metadata["sc2ts"]["samples_strain"].index(strain)]
        node = ts.node(u)
        sample_hash = hashlib.md5(strain.encode()).hexdigest()
        assert node.metadata["sc2ts"]["group_id"] == sample_hash

    @pytest.mark.parametrize("date", dates[1:])
    def test_node_mutation_counts(self, fx_ts_map, date):
        # Basic check to make sure our fixtures are what we expect.
        # NOTE: this is somewhat fragile as the numbers of nodes does change
        # a little depending on the exact solution that the HMM choses, for
        # example when there are multiple single-mutation matches at different
        # sites.
        ts = fx_ts_map[date]
        expected = {
            "2020-01-19": {"nodes": 3, "mutations": 3},
            "2020-01-24": {"nodes": 6, "mutations": 4},
            "2020-01-25": {"nodes": 8, "mutations": 6},
            "2020-01-28": {"nodes": 10, "mutations": 11},
            "2020-01-29": {"nodes": 12, "mutations": 15},
            "2020-01-30": {"nodes": 17, "mutations": 19},
            "2020-01-31": {"nodes": 18, "mutations": 21},
            "2020-02-01": {"nodes": 23, "mutations": 27},
            "2020-02-02": {"nodes": 28, "mutations": 39},
            "2020-02-03": {"nodes": 31, "mutations": 45},
            "2020-02-04": {"nodes": 35, "mutations": 50},
            "2020-02-05": {"nodes": 35, "mutations": 50},
            "2020-02-06": {"nodes": 40, "mutations": 54},
            "2020-02-07": {"nodes": 42, "mutations": 60},
            "2020-02-08": {"nodes": 47, "mutations": 61},
            "2020-02-09": {"nodes": 48, "mutations": 65},
            "2020-02-10": {"nodes": 49, "mutations": 69},
            "2020-02-11": {"nodes": 50, "mutations": 73},
            "2020-02-13": {"nodes": 53, "mutations": 76},
            "2020-02-15": {"nodes": 60, "mutations": 101},
        }
        assert ts.num_nodes == expected[date]["nodes"]
        assert ts.num_mutations == expected[date]["mutations"]

    @pytest.mark.parametrize(
        ["strain", "parent"],
        [
            ("SRR11397726", 5),
            ("SRR11397729", 5),
            ("SRR11597132", 7),
            ("SRR11597177", 7),
            ("SRR11597156", 7),
        ],
    )
    def test_exact_matches(self, fx_ts_map, strain, parent):
        ts = fx_ts_map[self.dates[-1]]
        md = ts.metadata["sc2ts"]
        assert strain not in md["samples_strain"]
        assert md["cumulative_stats"]["exact_matches"]["node"][str(parent)] >= 1


class TestSyntheticAlignments:
    def test_exact_match(self, tmp_path, fx_ts_map, fx_dataset):
        # Pick two unique strains and we should match exactly with them
        strains = ["SRR11597218", "ERR4204459"]
        fake_strains = ["fake" + s for s in strains]
        alignments = {
            name: fx_dataset.alignment[s] for name, s in zip(fake_strains, strains)
        }
        date = "2020-03-01"
        ds = sc2ts.dataset.tmp_dataset(tmp_path / "tmp.zarr", alignments, date=date)

        base_ts = fx_ts_map["2020-02-13"]
        ts = run_extend(
            dataset=ds,
            base_ts=base_ts,
            date=date,
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        assert ts.num_nodes == base_ts.num_nodes

        assert (
            sum(
                ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"][
                    "pango"
                ].values()
            )
            == sum(
                base_ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"][
                    "pango"
                ].values()
            )
            + 2
        )
        samples = ts.samples()
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        node_count = ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["node"]
        for strain, fake_strain in zip(strains, fake_strains):
            node = samples[samples_strain.index(strain)]
            assert node_count[str(node)] == 1

    def test_recombinant_example_1(self, fx_ts_map, fx_recombinant_example_1):
        base_ts = fx_ts_map["2020-02-13"]
        date = "2020-02-15"
        ts = fx_recombinant_example_1

        assert ts.num_nodes == base_ts.num_nodes + 3
        assert ts.num_edges == base_ts.num_edges + 4
        assert ts.num_samples == base_ts.num_samples + 2
        assert ts.num_mutations == base_ts.num_mutations + 1
        assert ts.num_trees == 2
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        assert samples_strain[-2:] == [
            "recombinant_example_1_0",
            "recombinant_example_1_1",
        ]

        group_id = "fc5a70591c67c3db84319c811fec2835"

        left_parent = 31
        right_parent = 46
        bp = 11083

        sample = ts.node(ts.samples()[-2])
        smd = sample.metadata["sc2ts"]
        assert smd["group_id"] == group_id
        assert smd["hmm_match"] == {
            "mutations": [],
            "path": [
                {"left": 0, "parent": left_parent, "right": bp},
                {"left": bp, "parent": right_parent, "right": 29904},
            ],
        }

        sample = ts.node(ts.samples()[-1])
        smd = sample.metadata["sc2ts"]
        assert smd["group_id"] == group_id
        assert smd["hmm_match"] == {
            "mutations": [
                {"derived_state": "C", "inherited_state": "A", "site_position": 9900}
            ],
            "path": [
                {"left": 0, "parent": left_parent, "right": bp},
                {"left": bp, "parent": right_parent, "right": 29904},
            ],
        }

        recomb_node = ts.node(ts.num_nodes - 1)
        assert recomb_node.flags == sc2ts.NODE_IS_RECOMBINANT
        smd = recomb_node.metadata["sc2ts"]
        assert smd["date_added"] == date
        assert smd["group_id"] == group_id

        edges = ts.tables.edges[ts.edges_child == recomb_node.id]
        assert len(edges) == 2
        assert edges[0].left == 0
        assert edges[0].right == bp
        assert edges[0].parent == left_parent
        assert edges[1].left == bp
        assert edges[1].right == 29904
        assert edges[1].parent == right_parent

        edges = ts.tables.edges[ts.edges_parent == recomb_node.id]
        assert len(edges) == 2
        assert edges[0].left == 0
        assert edges[0].right == 29904
        assert edges[0].child == ts.samples()[-2]
        assert edges[1].left == 0
        assert edges[1].right == 29904
        assert edges[1].child == ts.samples()[-1]

    def test_recombinant_example_2(self, fx_ts_map, fx_recombinant_example_2):
        base_ts = fx_ts_map["2020-02-13"]
        date = "2020-03-01"
        rts = fx_recombinant_example_2
        samples_strain = rts.metadata["sc2ts"]["samples_strain"]
        assert samples_strain[-3:] == ["left", "right", "recombinant_114:29825"]

        sample = rts.node(rts.samples()[-1])
        smd = sample.metadata["sc2ts"]
        assert smd["hmm_match"] == {
            "mutations": [],
            "path": [
                {"left": 0, "parent": 53, "right": 29825},
                {"left": 29825, "parent": 54, "right": 29904},
            ],
        }

    def test_all_As(self, tmp_path, fx_ts_map, fx_dataset):
        # Same as the recombinant_example_1() function above
        # Just to get something that looks like an alignment easily
        a = fx_dataset.alignment["SRR11597188"]
        a[1:] = 0
        alignments = {"crazytype": a}
        date = "2020-03-01"
        base_ts = fx_ts_map["2020-02-13"]
        ts = run_extend(
            dataset=sc2ts.dataset.tmp_dataset(
                tmp_path / "tmp.zarr", alignments, date=date
            ),
            base_ts=base_ts,
            date=date,
            match_db=si.MatchDb.initialise(tmp_path / "match.db"),
        )
        # Super high HMM cost means we don't add it in.
        assert ts.num_nodes == base_ts.num_nodes


class TestMatchingDetails:
    @pytest.mark.parametrize(
        ("strain", "parent"), [("SRR11597207", 34), ("ERR4205570", 47)]
    )
    @pytest.mark.parametrize("num_mismatches", [2, 3, 4])
    @pytest.mark.parametrize("direction", ["forward", "reverse"])
    @pytest.mark.parametrize("drop_vestigial", [False, True])
    def test_exact_matches(
        self,
        tmp_path,
        fx_ts_map,
        fx_dataset,
        strain,
        parent,
        num_mismatches,
        direction,
        drop_vestigial,
    ):
        ts = fx_ts_map["2020-02-10"]
        ts_path = tmp_path / "ts.trees"
        if drop_vestigial:
            ts = tree_ops.drop_vestigial_root_edge(ts)
        ts.dump(ts_path)

        runs = si.run_hmm(
            fx_dataset.path,
            ts_path,
            [strain],
            num_mismatches=num_mismatches,
            direction=direction,
        )
        assert len(runs) == 1
        assert runs[0].num_mismatches == num_mismatches
        assert runs[0].direction == direction
        s = runs[0].match
        assert len(s.mutations) == 0
        assert len(s.path) == 1
        assert s.path[0].parent == parent

    @pytest.mark.parametrize(
        ("strain", "parent", "position", "derived_state"),
        [
            ("ERR4206593", 47, 26994, "T"),
        ],
    )
    @pytest.mark.parametrize("num_mismatches", [2, 3, 4])
    def test_one_mismatch(
        self,
        fx_ts_map,
        fx_dataset,
        strain,
        parent,
        position,
        derived_state,
        num_mismatches,
    ):
        ts = fx_ts_map["2020-02-10"]
        runs = si.run_hmm(
            fx_dataset.path,
            ts.path,
            [strain],
            num_mismatches=num_mismatches,
        )
        assert len(runs) == 1
        assert runs[0].num_mismatches == num_mismatches
        assert runs[0].direction == "forward"
        s = runs[0].match
        assert len(s.mutations) == 1
        assert s.mutations[0].site_position == position
        assert s.mutations[0].derived_state == derived_state
        assert len(s.path) == 1
        assert s.path[0].parent == parent

    @pytest.mark.parametrize("num_mismatches", [2, 3, 4])
    def test_two_mismatches(
        self,
        fx_ts_map,
        fx_dataset,
        num_mismatches,
    ):
        strain = "SRR11597164"
        ts = fx_ts_map["2020-02-01"]
        runs = si.run_hmm(
            fx_dataset.path,
            ts.path,
            [strain],
            num_mismatches=num_mismatches,
        )
        assert len(runs) == 1
        assert runs[0].num_mismatches == num_mismatches
        assert runs[0].direction == "forward"
        s = runs[0].match
        assert len(s.path) == 1
        assert s.path[0].parent == 1
        assert len(s.mutations) == 2
        for mut in s.mutations:
            assert mut.is_reversion is False
            assert mut.is_immediate_reversion is False
        asjson = runs[0].asjson()
        assert json.loads(asjson) == runs[0].asdict()

    def test_match_recombinant(self, fx_ts_map):
        ts, s = recombinant_example_1(fx_ts_map)
        si.match_tsls(
            samples=[s],
            ts=ts,
            num_mismatches=2,
            mismatch_threshold=10,
        )
        interval_right = 11083
        left_parent = 31
        right_parent = 46

        m = s.hmm_match
        assert len(m.mutations) == 0
        assert len(m.path) == 2
        assert m.path[0].parent == left_parent
        assert m.path[0].left == 0
        assert m.path[0].right == interval_right
        assert m.path[1].parent == right_parent
        assert m.path[1].left == interval_right
        assert m.path[1].right == ts.sequence_length


class TestRunHmm:
    @pytest.mark.parametrize("direction", ["F", "R", "forwards", "backwards", "", None])
    def test_bad_direction(self, fx_dataset, fx_ts_map, direction):
        strain = "SRR11597164"
        ts = fx_ts_map["2020-02-01"]
        with pytest.raises(ValueError, match="Direction must be one of"):
            si.run_hmm(
                fx_dataset.path,
                ts.path,
                [strain],
                direction=direction,
                num_mismatches=3,
            )

    def test_no_strains(self, fx_dataset, fx_ts_map):
        ts = fx_ts_map["2020-02-01"]
        assert len(si.run_hmm(fx_dataset.path, ts.path, [], num_mismatches=3)) == 0


class TestBreakpointIntervals:
    def test_example_1(self, fx_ts_map):
        ts, s = recombinant_example_1(fx_ts_map)

        interval_left = 3788
        interval_right = 11083
        left_parent = 31
        right_parent = 46

        si.match_tsls(
            samples=[s],
            ts=ts,
            num_mismatches=2,
            mismatch_threshold=10,
        )
        m = s.hmm_match
        assert len(m.mutations) == 0
        assert len(m.path) == 2
        assert m.path[0].parent == left_parent
        assert m.path[0].left == 0
        assert m.path[0].right == interval_right
        assert m.path[1].parent == right_parent
        assert m.path[1].left == interval_right
        assert m.path[1].right == ts.sequence_length
        assert s.breakpoint_intervals == [(interval_left, interval_right)]

        si.match_tsls(
            samples=[s],
            ts=ts,
            num_mismatches=2,
            mismatch_threshold=10,
            mirror_coordinates=True,
        )
        m = s.hmm_match
        assert len(m.mutations) == 0
        assert len(m.path) == 2
        assert m.path[0].parent == left_parent
        assert m.path[0].left == 0
        assert m.path[0].right == interval_left
        assert m.path[1].parent == right_parent
        assert m.path[1].left == interval_left
        assert m.path[1].right == ts.sequence_length
        # The interval is the same whichever end of it the breakpoint is at
        assert s.breakpoint_intervals == [(interval_left, interval_right)]

    def test_example_3(self, fx_recombinant_example_3):
        ts = fx_recombinant_example_3
        strains = ts.metadata["sc2ts"]["samples_strain"]
        assert strains[-1].startswith("recomb")
        u = ts.samples()[-1]
        h = ts.genotype_matrix(samples=[u], alleles=tuple(sc2ts.IUPAC_ALLELES)).T[0]
        tables = ts.dump_tables()
        keep_edges = ts.edges_child < u
        tables.edges.keep_rows(keep_edges)
        tables.nodes[u] = tables.nodes[u].replace(flags=0)
        tables.sort()
        base_ts = tables.tree_sequence()

        s = si.Sample("3way", "2020-02-14", haplotype=h.astype(np.int8))
        si.match_tsls(
            samples=[s],
            ts=base_ts,
            num_mismatches=2,
            mismatch_threshold=10,
            mirror_coordinates=False,
        )
        m = s.hmm_match
        assert m.parents == [53, 54, 55]
        assert m.breakpoints == [0, 15001, 29825, 29904]
        assert s.breakpoint_intervals == [(114, 15001), (15010, 29825)]
        # Verify that these breakpoints correspond to the reverse-direction HMM
        si.match_tsls(
            samples=[s],
            ts=base_ts,
            num_mismatches=2,
            mismatch_threshold=10,
            mirror_coordinates=True,
        )
        m = s.hmm_match
        assert m.parents == [53, 54, 55]
        assert m.breakpoints == [0, 114, 15010, 29904]
        assert s.breakpoint_intervals == [(114, 15001), (15010, 29825)]

    def test_no_recombination(self, fx_ts_map):
        ts, s = recombinant_example_1(fx_ts_map)
        s.breakpoint_intervals = [(1, 2)]
        si.match_tsls(
            samples=[s],
            ts=ts,
            num_mismatches=si.NO_RECOMBINATION_NUM_MISMATCHES,
            mismatch_threshold=100,
        )
        assert len(s.hmm_match.path) == 1
        assert s.breakpoint_intervals == []

    def mosaics(self, ts, num, seed, *, noisy):
        """
        Return haplotypes that copy two or three nodes of the tree sequence
        in turn, where the nodes either side of each breakpoint differ at 4
        or more sites of both of their segments, so that the match is likely
        to be a recombinant. If noisy, they also have some mutations,
        deletions and missing data.
        """
        rng = np.random.default_rng(seed)
        nodes = np.unique(ts.edges_child)
        H = np.array(si.node_haplotypes(ts, list(nodes)), dtype=np.int8)
        haplotypes = []
        while len(haplotypes) < num:
            k = rng.integers(2, 4)
            rows = rng.choice(len(nodes), size=k, replace=False)
            breakpoints = np.sort(
                rng.choice(np.arange(1, ts.num_sites), size=k - 1, replace=False)
            )
            bounds = [0, *breakpoints, ts.num_sites]
            differ = H[rows[:-1]] != H[rows[1:]]
            if any(
                np.sum(differ[j, bounds[j] : bounds[j + 1]]) < 4
                or np.sum(differ[j, bounds[j + 1] : bounds[j + 2]]) < 4
                for j in range(k - 1)
            ):
                continue
            h = H[rows[0]].copy()
            for row, breakpoint in zip(rows[1:], breakpoints):
                h[breakpoint:] = H[row, breakpoint:]
            if noisy:
                sites = rng.choice(ts.num_sites, size=rng.integers(0, 4))
                h[sites] = rng.integers(0, 5, size=len(sites))
                h[rng.random(ts.num_sites) < rng.choice([0.01, 0.2])] = si.MISSING
            haplotypes.append(h)
        return haplotypes

    @pytest.mark.parametrize("mirror", [False, True])
    @pytest.mark.parametrize("deletions_as_missing", [False, True])
    @pytest.mark.parametrize("noisy", [False, True])
    def test_mosaics(
        self, fx_recombinant_example_3, mirror, deletions_as_missing, noisy
    ):
        # Compare the intervals with two other ways of computing them: by
        # moving each breakpoint for as long as the number of mismatches
        # stays the same, which is always the same; and from the sites at
        # which the parents differ, as sc2ts did before tsls returned the
        # intervals, which is the same unless the haplotype is missing or
        # mismatches both parents at one of those sites.
        ts = fx_recombinant_example_3
        haplotypes = self.mosaics(ts, 25, seed=7 + noisy, noisy=noisy)
        samples = [
            si.Sample(f"mosaic{j}", "2020-03-03", haplotype=h)
            for j, h in enumerate(haplotypes)
        ]
        si.match_tsls(
            samples,
            ts,
            num_mismatches=3,
            mismatch_threshold=30,
            mirror_coordinates=mirror,
            deletions_as_missing=deletions_as_missing,
        )
        num_breakpoints = 0
        num_exact = 0
        for sample in samples:
            path = sample.hmm_match.path
            h = sample.haplotype.copy()
            if deletions_as_missing:
                h[h == si.DELETION] = si.MISSING
            intervals = sample.breakpoint_intervals
            assert len(intervals) == len(path) - 1
            assert intervals == util.equal_cost_intervals(ts, h, path)
            parents_differ = util.parents_differ_intervals(ts, path)
            # When the haplotype has the allele of the parent it copies at
            # every site, the two are the same
            exact = len(sample.hmm_match.mutations) == 0 and np.all(h != si.MISSING)
            if exact:
                assert intervals == parents_differ
                num_exact += len(intervals)
            for j, (left, right) in enumerate(intervals):
                assert left <= parents_differ[j][0] <= path[j].right
                assert path[j].right <= parents_differ[j][1] <= right
                num_breakpoints += 1
        assert num_breakpoints >= 10
        if not noisy and not deletions_as_missing:
            assert num_exact >= 10


class TestExtractHaplotypes:
    @pytest.mark.parametrize(
        ["samples", "result"],
        [
            ([0], [[0]]),
            ([0, 1], [[0], [0]]),
            ([0, 3], [[0], [1]]),
            ([3, 0], [[1], [0]]),
            ([0, 1, 2, 3], [[0], [0], [0], [1]]),
            ([3, 1, 2, 3], [[1], [0], [0], [1]]),
            ([3, 3, 3, 3], [[1], [1], [1], [1]]),
        ],
    )
    def test_one_leaf_mutation(self, samples, result):
        # 3.00┊   6     ┊
        #     ┊ ┏━┻━┓   ┊
        # 2.00┊ ┃   5   ┊
        #     ┊ ┃ ┏━┻┓  ┊
        # 1.00┊ ┃ ┃  4  ┊
        #     ┊ ┃ ┃ ┏┻┓ ┊
        # 0.00┊ 0 1 2 3x┊
        #     0         1
        ts = tskit.Tree.generate_comb(4).tree_sequence
        tables = ts.dump_tables()
        tables.sites.add_row(0, "A")

        tables.mutations.add_row(site=0, node=3, derived_state="T")
        ts = tables.tree_sequence()
        nt.assert_array_equal(si.extract_haplotypes(ts, samples), result)


class TestNodeHaplotypes:
    """
    Note that node_haplotypes returns int32 (tskit's genotype dtype) while
    Sample.haplotype and reference_haplotype are int8. Comparisons work by
    numpy promotion, so the difference is not a bug.
    """

    def comb_ts(self, ancestral, derived, node=3):
        # 3.00┊   6     ┊
        #     ┊ ┏━┻━┓   ┊
        # 2.00┊ ┃   5   ┊
        #     ┊ ┃ ┏━┻┓  ┊
        # 1.00┊ ┃ ┃  4  ┊
        #     ┊ ┃ ┃ ┏┻┓ ┊
        # 0.00┊ 0 1 2 3x┊
        #     0         1
        tables = tskit.Tree.generate_comb(4).tree_sequence.dump_tables()
        tables.sites.add_row(0, ancestral)
        tables.mutations.add_row(site=0, node=node, derived_state=derived)
        return tables.tree_sequence()

    def test_iupac_codes_not_site_local_indexes(self):
        # The whole point of node_haplotypes over extract_haplotypes. With an
        # ancestral state of "A" the two agree by coincidence, so use "G".
        ts = self.comb_ts("G", "C")
        nt.assert_array_equal(si.extract_haplotypes(ts, [0, 3]), [[0], [1]])
        nt.assert_array_equal(si.node_haplotypes(ts, [0, 3]), [[2], [1]])
        assert core.IUPAC_ALLELES[2] == "G"
        assert core.IUPAC_ALLELES[1] == "C"

    @pytest.mark.parametrize(
        ["nodes", "result"],
        [
            ([0], [[2]]),
            ([3], [[1]]),
            ([0, 3], [[2], [1]]),
            # Reversed, so we're testing the unique_nodes.index() remap and not
            # just the order that set() happens to iterate in.
            ([3, 0], [[1], [2]]),
            ([0, 1, 2, 3], [[2], [2], [2], [1]]),
            ([3, 1, 2, 3], [[1], [2], [2], [1]]),
            ([3, 3, 3, 3], [[1], [1], [1], [1]]),
        ],
    )
    def test_duplicates_and_order(self, nodes, result):
        ts = self.comb_ts("G", "C")
        nt.assert_array_equal(si.node_haplotypes(ts, nodes), result)

    def test_empty_nodes(self):
        assert si.node_haplotypes(self.comb_ts("G", "C"), []) == []

    def test_returned_rows_alias(self):
        # Duplicated entries are the same row of the underlying matrix, so a
        # caller writing into one array changes the other.
        ts = self.comb_ts("G", "C")
        h = si.node_haplotypes(ts, [0, 0])
        assert np.shares_memory(h[0], h[1])
        h[0][0] = 9
        assert h[1][0] == 9

    def test_internal_nodes(self):
        # Any node ID is allowed, not just samples. Node 4 is the parent of the
        # mutated leaf 3, so it keeps the ancestral state.
        ts = self.comb_ts("G", "C")
        nt.assert_array_equal(si.node_haplotypes(ts, [4, 5, 6]), [[2], [2], [2]])

    def test_isolated_node_reads_as_ancestral(self):
        # isolated_as_missing=False, so a node with no ancestry gets the
        # ancestral state rather than MISSING.
        tables = tskit.TableCollection(sequence_length=2)
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)  # 0, isolated
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)  # 1
        tables.nodes.add_row(time=1)  # 2, root
        tables.edges.add_row(0, 2, parent=2, child=1)
        tables.sites.add_row(0, "G")
        tables.sort()
        ts = tables.tree_sequence()
        nt.assert_array_equal(si.node_haplotypes(ts, [0]), [[2]])
        assert si.node_haplotypes(ts, [0])[0][0] != si.MISSING

    def test_deletion_allele(self):
        ts = self.comb_ts("G", "-")
        nt.assert_array_equal(si.node_haplotypes(ts, [3]), [[si.DELETION]])

    def test_node_out_of_bounds(self):
        ts = self.comb_ts("G", "C")
        with pytest.raises(tskit.LibraryError, match="Node out of bounds"):
            si.node_haplotypes(ts, [ts.num_nodes])

    def test_non_iupac_allele(self):
        # N is not in IUPAC_ALLELES, so the allele map lookup fails. Contrast
        # with reference_haplotype, which maps it to MISSING.
        ts = self.comb_ts("N", "C")
        with pytest.raises(tskit.LibraryError, match="allele was not found"):
            si.node_haplotypes(ts, [0])


@pytest.fixture
def fx_ts_exact_matches(fx_ts_map, fx_match_db):
    ts = fx_ts_map["2020-02-13"]
    tsp = si.append_exact_matches(ts, fx_match_db)
    return tsp


class TestMapParsimony:
    def test_example(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        sites = [1547, 3951, 3952, 3953]
        result = si.map_parsimony(ts, fx_dataset, sites)
        report = result.report
        assert list(report.site.values) == sites
        assert np.all(report.old == 1)
        assert np.all(report.new == 1)
        assert np.all(report.intersection == 1)

        new_ts = result.tree_sequence
        for pos in sites:
            site = new_ts.site(position=pos)
            for mut in site.mutations:
                assert mut.metadata["sc2ts"]["type"] == "post_parsimony"

    def test_example_minimised_md(self, fx_ts_min_2020_02_15, fx_dataset):
        ts = fx_ts_min_2020_02_15
        sites = [1547, 3951, 3952, 3953]
        result = si.map_parsimony(ts, fx_dataset, sites)
        report = result.report
        assert list(report.site.values) == sites
        assert np.all(report.old == 1)
        assert np.all(report.new == 1)
        assert np.all(report.intersection == 1)

        new_ts = result.tree_sequence
        for pos in sites:
            site = new_ts.site(position=pos)
            for mut in site.mutations:
                assert mut.metadata == b""

    def test_example_minimised_zero_sites(self, fx_ts_min_2020_02_15, fx_dataset):
        ts = fx_ts_min_2020_02_15
        sites = []
        result = si.map_parsimony(ts, fx_dataset, sites)
        report = result.report
        assert report.shape[0] == 0
        ts.tables.assert_equals(
            result.tree_sequence.tables, ignore_metadata=True, ignore_provenance=True
        )

    def test_empty(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        result = si.map_parsimony(ts, fx_dataset, [])
        ts.tables.assert_equals(
            result.tree_sequence.tables, ignore_metadata=True, ignore_provenance=True
        )
        assert result.report.shape[0] == 0

    def test_empty_all_sites(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        result = si.map_parsimony(ts, fx_dataset)
        assert result.report.shape[0] == ts.num_sites

    def test_missing_sites(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        missing_positions = [56, 57, 58, 59, 60]
        assert len(set(missing_positions) & set(ts.sites_position.astype(int))) == 0

        result = si.map_parsimony(ts, fx_dataset, missing_positions)
        assert (
            len(
                set(missing_positions)
                & set(result.tree_sequence.sites_position.astype(int))
            )
            == 5
        )
        assert list(result.report.site) == missing_positions
        assert np.all(result.report.old == 0)
        assert np.all(result.report.new == 0)
        assert np.all(result.report.intersection == 0)

    def test_readd_existing_site(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        site = ts.site(position=203)
        assert len(site.mutations) == 1
        ts_del = ts.delete_sites([site.id])

        result = si.map_parsimony(ts_del, fx_dataset, [site.position])
        new_site = result.tree_sequence.site(position=site.position)
        assert new_site.ancestral_state == site.ancestral_state
        assert new_site.position == site.position
        assert new_site.id == site.id

        ts.tables.assert_equals(
            result.tree_sequence.tables, ignore_metadata=True, ignore_provenance=True
        )
        assert result.report.shape[0] == 1
        assert np.all(result.report.old == 0)
        assert np.all(result.report.new == 1)
        assert np.all(result.report.intersection == 0)

    def test_example_exact_matches(self, fx_ts_exact_matches, fx_dataset):
        ts = fx_ts_exact_matches
        sites = [1547, 3951, 3952, 3953]
        result = si.map_parsimony(ts, fx_dataset, sites)
        result = si.map_parsimony(ts, fx_dataset, sites)
        report = result.report
        assert list(report.site.values) == sites
        assert np.all(report.old == 1)
        assert np.all(report.new == 1)
        assert np.all(report.intersection == 1)

    def test_validate(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        sites = [1547, 3951, 3952, 3953]
        result = si.map_parsimony(ts, fx_dataset, sites)
        validation.validate(result.tree_sequence, fx_dataset, deletions_as_missing=False)

    def test_provenance(self, fx_ts_map, fx_dataset):
        ts = fx_ts_map["2020-02-13"]
        sites = [1547, 3951, 3952, 3953]
        result = si.map_parsimony(ts, fx_dataset, sites)
        tsp = result.tree_sequence
        assert tsp.num_provenances == ts.num_provenances + 1
        prov = tsp.provenance(-1)
        assert json.loads(prov.record)["parameters"] == {
            "command": "map_parsimony",
            "dataset": str(fx_dataset.path),
            "sites": sites,
        }


class TestAppendExactMatches:
    def test_validate(self, fx_ts_exact_matches, fx_dataset):
        validation.validate(fx_ts_exact_matches, fx_dataset)

    def test_example_properties(self, fx_ts_exact_matches):
        ts = fx_ts_exact_matches
        samples_strain = ts.metadata["sc2ts"]["samples_strain"]
        assert [ts.node(u).metadata["strain"] for u in ts.samples()] == samples_strain
        assert ts.num_nodes == 61
        tree = ts.first()
        assert tree.num_roots == 1

    def test_metadata_flags(self, fx_ts_exact_matches):
        md = fx_ts_exact_matches.metadata["sc2ts"]
        assert md["includes_exact_matches"]

    def test_times_agree(self, fx_ts_exact_matches):
        ts = fx_ts_exact_matches
        date_to_time = {}
        time_to_date = {}
        for u in ts.samples():
            node = ts.node(u)
            time = node.time
            date = node.metadata["date"]
            if date not in date_to_time:
                date_to_time[date] = time
            assert date_to_time[date] == time
            if time not in time_to_date:
                time_to_date[time] = date
            assert time_to_date[time] == date

    def test_flags(self, fx_ts_exact_matches):
        ts = fx_ts_exact_matches
        assert np.all(
            ts.nodes_flags[-8:] == sc2ts.NODE_IS_EXACT_MATCH | tskit.NODE_IS_SAMPLE
        )

    def test_exact_match_counts(self, fx_ts_exact_matches):
        ts = fx_ts_exact_matches
        tree = ts.first()
        node_count = ts.metadata["sc2ts"]["cumulative_stats"]["exact_matches"]["node"]
        for u in tree.nodes():
            num_exact_matches = 0
            for v in tree.children(u):
                if (ts.nodes_flags[v] & sc2ts.NODE_IS_EXACT_MATCH) > 0:
                    num_exact_matches += 1
            assert node_count.get(str(u), 0) == num_exact_matches

    def test_provenance(self, fx_ts_map, fx_match_db):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.append_exact_matches(ts, fx_match_db)
        assert tsp.num_provenances == ts.num_provenances + 1
        prov = tsp.provenance(-1)
        assert json.loads(prov.record)["parameters"] == {
            "command": "append_exact_matches",
            "match_db": str(fx_match_db.path),
        }


class TestMinimiseMetadata:
    def test_equivalent(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.minimise_metadata(ts)
        ts.tables.assert_equals(tsp.tables, ignore_metadata=True, ignore_provenance=True)

    def test_properties(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tables = si.minimise_metadata(ts).dump_tables()
        assert tables.metadata == {"time_zero_date": "2020-02-13"}
        assert len(tables.sites.metadata) == 0
        assert len(tables.mutations.metadata) == 0

    @pytest.mark.parametrize("pango_field", ["Viridian_pangolin", "Viridian_scorpio"])
    def test_fields(self, fx_ts_map, pango_field):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.minimise_metadata(ts, {"strain": "sample_id", pango_field: "pango"})
        for u in tsp.samples():
            md_old = ts.node(u).metadata
            md_new = tsp.node(u).metadata
            if "strain" in md_old:
                assert md_old["strain"] == md_new["sample_id"]
                assert md_old[pango_field] == md_new["pango"]
            else:
                assert md_new == {"sample_id": "", pango: ""}

    def test_dataframe_access(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.minimise_metadata(
            ts, {"strain": "sample_id", "Viridian_pangolin": "pango"}
        )
        data = tsp.nodes_metadata
        cols = {k: data[k].astype(str) for k in data.dtype.names}
        df = pd.DataFrame(cols)
        for u, row in df.iterrows():
            node = ts.node(u)
            md = node.metadata
            if node.is_sample():
                assert row.sample_id == md["strain"]
                assert row.pango == md["Viridian_pangolin"]
            else:
                assert row.sample_id == md.get("strain", "")
                assert row.pango == ""

    def test_provenance(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.minimise_metadata(ts)
        assert tsp.num_provenances == ts.num_provenances + 1
        prov = tsp.provenance(-1)
        assert json.loads(prov.record)["parameters"] == {
            "command": "minimise_metadata",
            "field_mapping": {"strain": "sample_id"},
        }


class TestPushUpRecombinantMutations:
    def test_no_recombinants(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.push_up_unary_recombinant_mutations(ts)
        ts.tables.assert_equals(tsp.tables, ignore_provenance=True)

    def test_recombinant_example_1(self, fx_recombinant_example_1):
        ts = fx_recombinant_example_1
        tsp = si.push_up_unary_recombinant_mutations(ts)
        ts.tables.assert_equals(tsp.tables, ignore_provenance=True)

    def test_recombinant_example_2(self, fx_recombinant_example_2):
        ts = fx_recombinant_example_2
        tsp = si.push_up_unary_recombinant_mutations(ts)
        ts.tables.assert_equals(tsp.tables, ignore_provenance=True)

    def test_recombinant_example_3(self, fx_recombinant_example_3):
        ts = fx_recombinant_example_3
        tsp = si.push_up_unary_recombinant_mutations(ts)
        ts.tables.assert_equals(tsp.tables, ignore_provenance=True)

    def test_recombinant_example_4(self, fx_recombinant_example_4):
        ts = fx_recombinant_example_4
        site = 2500
        mut = ts.site(site).mutations[0]
        assert mut.node == 55
        tsp = si.push_up_unary_recombinant_mutations(ts)
        mut = tsp.site(site).mutations[0]
        assert mut.node == 56

    def recombinant_example(self, extra_partial_child):
        # Root 0 with children 1 and 2. Recombinant node 3 inherits from
        # 1 on [0, 5) and 2 on [5, 10). Sample 4 is a full-span child of 3
        # carrying a mutation. Optionally, sample 5 is also a child of 3
        # over [0, 5), so that 3 is not unary.
        tables = tskit.TableCollection(10)
        tables.nodes.add_row(time=4)
        tables.nodes.add_row(time=3)
        tables.nodes.add_row(time=3)
        tables.nodes.add_row(flags=core.NODE_IS_RECOMBINANT, time=2)
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
        tables.edges.add_row(0, 10, 0, 1)
        tables.edges.add_row(0, 10, 0, 2)
        tables.edges.add_row(0, 5, 1, 3)
        tables.edges.add_row(5, 10, 2, 3)
        tables.edges.add_row(0, 10, 3, 4)
        if extra_partial_child:
            tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=0)
            tables.edges.add_row(0, 5, 3, 5)
        tables.sites.add_row(2, "A")
        tables.mutations.add_row(site=0, node=4, derived_state="T", time=0)
        tables.sort()
        return tables.tree_sequence()

    def test_unary_full_span_child(self):
        ts = self.recombinant_example(extra_partial_child=False)
        tsp = si.push_up_unary_recombinant_mutations(ts)
        assert tsp.mutation(0).node == 3
        assert tsp.mutation(0).time == 2
        np.testing.assert_array_equal(ts.genotype_matrix(), tsp.genotype_matrix())

    def test_full_span_child_with_partial_sibling(self):
        ts = self.recombinant_example(extra_partial_child=True)
        tsp = si.push_up_unary_recombinant_mutations(ts)
        ts.tables.assert_equals(tsp.tables, ignore_provenance=True)

    def test_provenance(self, fx_ts_map):
        ts = fx_ts_map["2020-02-13"]
        tsp = si.push_up_unary_recombinant_mutations(ts)
        assert tsp.num_provenances == ts.num_provenances + 1
        prov = tsp.provenance(-1)
        assert json.loads(prov.record)["parameters"] == {
            "command": "push_up_unary_recombinant_mutations"
        }


class TestRematchRecombinantJsonRoundTrip:
    def assert_round_trip(self, result):
        assert isinstance(result, si.RematchRecombinantsResult)
        d = result.asdict()
        rt = si.RematchRecombinantsResult.fromdict(d)
        assert rt == result
        d2 = json.loads(json.dumps(d))
        rt = si.RematchRecombinantsResult.fromdict(d2)
        assert rt == result

    def test_ba2_recombinant(self):
        ts = tskit.load("tests/data/ba2_recomb.ts")
        re_node = 15
        base_ts = ts.simplify(
            range(re_node),
            keep_unary=True,
            update_sample_flags=False,
            filter_sites=False,
        )
        result = si.rematch_recombinant(base_ts, ts, re_node, num_mismatches=4)
        self.assert_round_trip(result)

    def test_recombinant_example_1(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        base_ts = tskit.load(info.base_ts)
        recomb_ts = tskit.load(info.recomb_ts)

        result = si.rematch_recombinant(base_ts, recomb_ts, 55, num_mismatches=2)
        self.assert_round_trip(result)


class TestRematchRecombinantLbsJsonRoundTrip:
    def assert_round_trip(self, result):
        assert isinstance(result, si.RematchRecombinantsLbsResult)
        d = result.asdict()
        rt = si.RematchRecombinantsLbsResult.fromdict(d)
        assert rt == result
        d2 = json.loads(json.dumps(d))
        rt = si.RematchRecombinantsLbsResult.fromdict(d2)
        assert rt == result

    def test_ba2_recombinant(self):
        ts = tskit.load("tests/data/ba2_recomb.ts")
        re_node = 15
        result = si.rematch_recombinant_lbs(ts, re_node, num_mismatches=4)
        self.assert_round_trip(result)

    def test_recombinant_example_1(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        recomb_ts = tskit.load(info.recomb_ts)

        result = si.rematch_recombinant_lbs(recomb_ts, 55, num_mismatches=2)
        self.assert_round_trip(result)


class TestRematchRecombinants:
    def test_bad_node(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        base_ts = tskit.load(info.base_ts)
        recomb_ts = tskit.load(info.recomb_ts)
        with pytest.raises(ValueError, match="not a recombinant"):
            si.rematch_recombinant(base_ts, recomb_ts, 0, num_mismatches=2)

    def test_recombinant_example_1(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        base_ts = tskit.load(info.base_ts)
        recomb_ts = tskit.load(info.recomb_ts)

        result = si.rematch_recombinant(base_ts, recomb_ts, 55, num_mismatches=2)
        assert result.recombinant == 55
        assert result.original_match.parents == [31, 46]
        assert len(result.original_match.mutations) == 1
        assert result.no_recomb_match.parents == [31]
        assert len(result.no_recomb_match.mutations) == 3

    def test_ba2_recombinant(self):
        ts = tskit.load("tests/data/ba2_recomb.ts")

        re_node = 15

        # Nodes are arranged in increasing time order so to get the base
        # we just chop off nodes with ID >= re_node
        base_ts = ts.simplify(
            range(re_node),
            keep_unary=True,
            update_sample_flags=False,
            filter_sites=False,
        )

        result = si.rematch_recombinant(base_ts, ts, re_node, num_mismatches=4)
        assert result.recombinant == re_node
        assert result.original_match.parents == [8, 14]
        assert len(result.original_match.mutations) == 31
        # Rematching the recombinant matches to an ancestor of the right parent.
        assert result.no_recomb_match.parents == [11]
        assert len(result.no_recomb_match.mutations) == 36


class TestRematchRecombinantsLbs:
    def test_bad_node(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        base_ts = tskit.load(info.base_ts)
        recomb_ts = tskit.load(info.recomb_ts)
        with pytest.raises(ValueError, match="not a recombinant"):
            si.rematch_recombinant_lbs(recomb_ts, 0, num_mismatches=2)

    def test_recombinant_example_1(self, fx_recombinant_example_1_info):
        info = fx_recombinant_example_1_info
        base_ts = tskit.load(info.base_ts)
        recomb_ts = tskit.load(info.recomb_ts)

        result = si.rematch_recombinant_lbs(recomb_ts, 55, num_mismatches=2)
        assert result.recombinant == 55
        assert result.original_match.parents == [31, 46]
        assert len(result.original_match.mutations) == 1

        assert result.recomb_match.parents == [31, 46]
        assert len(result.recomb_match.mutations) == 0

        lbs = result.long_branch_split
        assert lbs.target_node == 31
        assert lbs.new_node == recomb_ts.num_nodes
        assert [mut.site_position for mut in lbs.moved_mutations] == [871, 3027, 3787]
        assert lbs.asdict() == result.asdict()["long_branch_split"]

        with pytest.raises(ValueError, match="Proposed rewire path is recomb"):
            si.rewire_long_branch_splits(recomb_ts, [result])

    def test_ba2_recombinant(self):
        ts = tskit.load("tests/data/ba2_recomb.ts")

        re_node = 15

        result = si.rematch_recombinant_lbs(ts, re_node, num_mismatches=4)
        assert result.recombinant == re_node
        assert result.original_match.parents == [8, 14]
        assert len(result.original_match.mutations) == 31
        assert result.original_match.parents == [8, 14]
        assert len(result.original_match.mutations) == 31
        assert result.recomb_match.parents == [8, 14]
        # One of the mutations isn't on the recombinant
        assert len(result.recomb_match.mutations) == 30

        lbs = result.long_branch_split
        assert lbs.hmm_match.parents == [ts.num_nodes]
        assert len(lbs.hmm_match.mutations) == 25
        lbs_node = 9
        assert lbs.new_node == ts.num_nodes
        assert lbs.target_node == lbs_node

        rewired_ts = si.rewire_long_branch_splits(ts, [result])
        assert rewired_ts.num_mutations == ts.num_mutations - 5
        assert rewired_ts.num_nodes == ts.num_nodes + 1
        assert rewired_ts.num_trees == 1
        assert rewired_ts.nodes_flags[re_node] == 0
        assert_sequences_equal(ts, rewired_ts)
