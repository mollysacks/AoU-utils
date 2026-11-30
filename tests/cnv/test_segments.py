import pandas as pd
import pytest

from aou_utils.cnv import segments


def calls(rows):
    return pd.DataFrame(rows, columns=segments.COLUMNS)


def test_standardize_plink_style():
    raw = pd.DataFrame({"IID": [1, 1, 2, 3], "CHR": [1, 23, "chr2", 5], "BP1": [100, 200, 300, 400],
                        "BP2": [200, 400, 500, 900], "TYPE": [1, 3, 0, 2]})
    out = segments.standardize(raw, person_id="IID", chrom="CHR", start="BP1", end="BP2", type="TYPE",
                               del_values=(0, 1), dup_values=(3, 4))
    assert list(out.columns) == segments.COLUMNS
    assert out["type"].tolist() == ["DEL", "DUP", "DEL"]  # copy number 2 dropped
    assert out["chrom"].tolist() == ["1", "X", "2"]


def test_standardize_rejects_bad_coordinates():
    raw = pd.DataFrame({"person_id": [1], "chrom": ["1"], "start": [500], "end": [500], "type": ["del"]})
    with pytest.raises(ValueError, match="end <= start"):
        segments.standardize(raw)


def test_filter_calls():
    c = calls([[1, "1", 0, 50_000, "DEL"], [1, "1", 0, 2_000_000, "DUP"], [2, "X", 0, 100_000, "DEL"]])
    assert len(segments.filter_calls(c, min_size=10_000)) == 2  # chrX dropped by default
    assert len(segments.filter_calls(c, min_size=1_000_000)) == 1
    assert len(segments.filter_calls(c, max_size=60_000, chroms=segments.AUTOSOMES + ("X",))) == 1
    assert len(segments.filter_calls(c, types=("DEL",), people=[2], chroms=("X",))) == 1


def test_merge_overlaps_merges_within_person_type_chrom_only():
    c = calls([
        [1, "1", 100, 300, "DEL"], [1, "1", 200, 400, "DEL"], [1, "1", 150, 250, "DEL"],  # -> 100-400
        [1, "1", 500, 600, "DEL"],                                                        # separate
        [1, "1", 250, 350, "DUP"],                                                        # other type
        [1, "2", 100, 300, "DEL"],                                                        # other chrom
        [2, "1", 100, 300, "DEL"],                                                        # other person
        [3, "1", 100, 1000, "DEL"], [3, "1", 200, 300, "DEL"], [3, "1", 900, 1100, "DEL"],  # nested, then overlaps the first
    ])
    m = segments.merge_overlaps(c)
    got = set(map(tuple, m[segments.COLUMNS].itertuples(index=False)))
    assert got == {(1, "1", 100, 400, "DEL"), (1, "1", 500, 600, "DEL"), (1, "1", 250, 350, "DUP"),
                   (1, "2", 100, 300, "DEL"), (2, "1", 100, 300, "DEL"), (3, "1", 100, 1100, "DEL")}


def test_burden_includes_people_without_cnvs():
    c = calls([[1, "1", 0, 1_500_000, "DEL"], [1, "1", 1_000_000, 2_000_000, "DEL"],
               [1, "3", 0, 500_000, "DUP"], [2, "2", 0, 250_000, "DUP"], [99, "1", 0, 10, "DEL"]])
    b = segments.burden(c, people=[1, 2, 3])
    assert b.index.tolist() == [1, 2, 3]
    assert b.loc[1, "del_mb"] == pytest.approx(2.0) and b.loc[1, "del_n"] == 1  # overlap merged
    assert b.loc[1, "dup_mb"] == pytest.approx(0.5) and b.loc[1, "cnv_mb"] == pytest.approx(2.5)
    assert b.loc[2, "del_mb"] == 0 and b.loc[2, "dup_n"] == 1 and b.loc[2, "cnv_n"] == 1
    assert (b.loc[3] == 0).all()


def test_burden_with_no_calls_or_one_type():
    empty = calls([])
    assert (segments.burden(empty, people=[1, 2]) == 0).all().all()
    only_dels = calls([[1, "1", 0, 1_000_000, "DEL"]])
    b = segments.burden(only_dels, people=[1, 2])
    assert b.loc[1, "del_mb"] == pytest.approx(1.0) and (b["dup_mb"] == 0).all()


def test_burden_rejects_duplicate_people():
    with pytest.raises(ValueError, match="duplicate"):
        segments.burden(calls([]), people=[1, 1])


def test_read_plink_cnv(tmp_path):
    path = tmp_path / "calls.cnv"
    path.write_text(
        "     FID       IID  CHR         BP1         BP2  TYPE   SCORE  SITES\n"
        "  fam1   1000001    1      100000      300000     1   12.5     20\n"
        "  fam1   1000001   16    29500000    30200000     3   30.1     95\n"
        "  fam2   1000002   23     5000000     5100000     0    8.0      7\n"
        "  fam3   1000003    2      100000      200000     2    1.0      5\n"
    )
    c = segments.read_plink_cnv(path)
    assert list(c.columns) == segments.COLUMNS + ["score", "sites"]
    assert c["person_id"].dtype == "int64" and c["person_id"].tolist() == [1000001, 1000001, 1000002]
    assert c["type"].tolist() == ["DEL", "DUP", "DEL"] and c["chrom"].tolist() == ["1", "16", "X"]
    assert len(segments.filter_calls(c, min_sites=10, chroms=segments.AUTOSOMES + ("X",))) == 2


def test_burden_rejects_mismatched_ids():
    c = calls([["1000001", "1", 0, 1_000_000, "DEL"]])  # string IDs vs integer people
    with pytest.raises(ValueError, match="IDs match"):
        segments.burden(c, people=[1000001, 1000002])


def test_covering():
    c = calls([[1, "15", 78_500_000, 78_700_000, "DEL"], [2, "15", 78_590_583, 78_600_000, "DUP"],
               [3, "15", 78_000_000, 78_590_582, "DEL"], [4, "14", 78_500_000, 78_700_000, "DEL"]])
    hits = segments.covering(c, "chr15", 78_590_583)
    assert hits["person_id"].tolist() == [1, 2]  # 3 ends 1 bp before; 4 is on another chromosome
    assert segments.covering(c, 15, 78_590_583)["person_id"].tolist() == [1, 2]


PLT_HEADER = "chrom\tlocusStart\tlocusEnd\tlocusSize\tlocusType\talgorithm\tconsStart\tconsEnd\tconsCallType\tsampleId\n"


def test_read_plt(tmp_path):
    a, b = tmp_path / "a.plt", tmp_path / "b.plt"
    a.write_text(PLT_HEADER
                 + "chr15\t78000000\t79000000\t1000000\tDEL\tIP,UP\t78100000\t78900000\tDEL\t1001\n"
                 + "chr1\t100\t5000\t4900\tDUP\tUP\t200\t4000\tDUP\t1002\n")
    b.write_text(PLT_HEADER + "15\t70000000\t71000000\t1000000\tDUP\tIP\t70100000\t70900000\tduplication\t1003\n")
    c = segments.read_plt([a, b])
    assert list(c.columns) == segments.COLUMNS
    assert c["person_id"].tolist() == [1001, 1002, 1003] and c["person_id"].dtype == "int64"
    assert c.loc[0, ["start", "end"]].tolist() == [78100000, 78900000]  # consensus coordinates
    assert c["type"].tolist() == ["DEL", "DUP", "DUP"] and c["chrom"].tolist() == ["15", "1", "15"]
    only15 = segments.read_plt([a, b], chroms=[15])
    assert only15["person_id"].tolist() == [1001, 1003]
    assert c.attrs["dropped"] == 0


def test_read_plt_drops_deldup(tmp_path):
    p = tmp_path / "d.plt"
    p.write_text(PLT_HEADER
                 + "chr1	100	5000	4900	DELDUP	IP,UP	200	4000	DELDUP	1001\n"
                 + "chr1	100	5000	4900	DEL	IP,UP	200	4000	DEL	1002\n")
    c = segments.read_plt(p)
    assert c["person_id"].tolist() == [1002] and c.attrs["dropped"] == 1


def test_read_plt_rejects_unknown_types_and_blanks(tmp_path):
    p = tmp_path / "x.plt"
    p.write_text(PLT_HEADER + "chr1\t100\t5000\t4900\tCNV\tUP\t200\t4000\tCNV\t1002\n")
    with pytest.raises(ValueError, match="unrecognized consCallType"):
        segments.read_plt(p)
    p.write_text(PLT_HEADER + "chr1\t100\t5000\t4900\tDEL\tUP\t\t4000\tDEL\t1002\n")
    with pytest.raises(ValueError, match="blank consensus"):
        segments.read_plt(p)
