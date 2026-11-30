"""Segment-level CNV calls and per-person CNV burden.

Calls are a DataFrame with one row per CNV and the columns in `COLUMNS`:
person_id, chrom ('1'..'22', 'X', 'Y'; no 'chr' prefix), start, end (bp, end > start), type ('DEL'/'DUP'),
optionally followed by extra columns such as `sites` (number of probes) and `score`.
`read_plink_cnv` reads array calls in PLINK .cnv format (as in the PGC CNV pipeline); `standardize`
builds the standard table from other column names or codings.
"""

import numpy as np
import pandas as pd

COLUMNS = ["person_id", "chrom", "start", "end", "type"]
AUTOSOMES = tuple(str(c) for c in range(1, 23))
TYPES = ("DEL", "DUP")


def _chrom(values: pd.Series) -> pd.Series:
    """'chr1' / 1 / '1' -> '1'; 'chrX' / 23 -> 'X'; 24 -> 'Y' (PLINK numbering)."""
    c = values.astype(str).str.strip().str.replace(r"^chr", "", regex=True, case=False).str.upper()
    return c.replace({"23": "X", "24": "Y"})


def standardize(calls: pd.DataFrame, person_id: str = "person_id", chrom: str = "chrom",
                start: str = "start", end: str = "end", type: str = "type",
                del_values=("DEL",), dup_values=("DUP",), extra: dict = None) -> pd.DataFrame:
    """Rename and recode a table of CNV calls to the standard `COLUMNS`.

    `del_values` / `dup_values` are the values of the `type` column that mean a deletion or a
    duplication (e.g. copy numbers (0, 1) and (3, 4) for a PLINK .cnv TYPE column). They are compared
    as strings, case-insensitively. Rows of any other type are dropped. Raises if a CNV has end <= start.
    `extra` maps new column names to source columns to keep after the standard ones, e.g.
    {"sites": "SITES"}.
    """
    out = pd.DataFrame({
        "person_id": calls[person_id].to_numpy(),
        "chrom": _chrom(calls[chrom]).to_numpy(),
        "start": calls[start].astype("int64").to_numpy(),
        "end": calls[end].astype("int64").to_numpy(),
    })
    for new, source in (extra or {}).items():
        out[new] = calls[source].to_numpy()
    raw_type = calls[type].astype(str).str.strip().str.upper().to_numpy()
    dels = {str(v).upper() for v in del_values}
    dups = {str(v).upper() for v in dup_values}
    out["type"] = np.select([np.isin(raw_type, list(dels)), np.isin(raw_type, list(dups))],
                            ["DEL", "DUP"], default="")
    out = out.loc[out["type"] != "", COLUMNS + list(extra or {})].reset_index(drop=True)
    bad = out["end"] <= out["start"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} CNVs have end <= start")
    return out


def read_plink_cnv(path, del_values=(0, 1), dup_values=(3, 4), int_ids: bool = True) -> pd.DataFrame:
    """PLINK .cnv file (FID IID CHR BP1 BP2 TYPE SCORE SITES; whitespace-delimited) -> standard calls.

    TYPE is the copy number: `del_values` count as deletions and `dup_values` as duplications.
    person_id is the IID, converted to int64 (raises if an IID isn't numeric) unless int_ids=False.
    SCORE and SITES are kept as `score` and `sites` when present.
    """
    raw = pd.read_csv(path, sep=r"\s+")
    extra = {new: old for new, old in (("score", "SCORE"), ("sites", "SITES")) if old in raw.columns}
    calls = standardize(raw, person_id="IID", chrom="CHR", start="BP1", end="BP2", type="TYPE",
                        del_values=del_values, dup_values=dup_values, extra=extra)
    if int_ids:
        calls["person_id"] = calls["person_id"].astype("int64")
    return calls


PLT_DEL = ("DEL", "DELETION", "LOSS")
PLT_DUP = ("DUP", "DUPLICATION", "GAIN")
PLT_DROP = ("DELDUP",)  # iPattern and PennCNV disagree on the direction


def read_plt(paths, chroms=None, del_values=PLT_DEL, dup_values=PLT_DUP, drop_values=PLT_DROP,
             int_ids: bool = True) -> pd.DataFrame:
    """Merged iPattern/PennCNV calls from the array pipeline (*.formatted_Merge_IP_UP.plt; tab-separated,
    ~1000 samples per file) -> standard calls, using the consensus coordinates and type
    (consStart, consEnd, consCallType) and sampleId as person_id.

    `paths` is one file or a list of files. `chroms` keeps only those chromosomes (saves memory when
    only a region is needed). Calls whose consCallType is in `drop_values` (DELDUP: the callers
    disagree on the direction) are dropped; the number dropped is in `calls.attrs["dropped"]`.
    Raises if a consensus field is blank or consCallType has any other value that isn't in
    del_values / dup_values (compared case-insensitively), rather than dropping those rows.
    """
    if isinstance(paths, (str, bytes)) or not hasattr(paths, "__iter__"):
        paths = [paths]
    keep = None if chroms is None else set(_chrom(pd.Series(list(chroms))))
    cols = ["sampleId", "chrom", "consStart", "consEnd", "consCallType"]
    known = {str(v).upper() for v in (*del_values, *dup_values)}
    drop = {str(v).upper() for v in drop_values}
    pieces, dropped = [], 0
    for path in paths:
        raw = pd.read_csv(path, sep="\t", usecols=cols, dtype={"chrom": str, "consCallType": str})
        if keep is not None:
            raw = raw[_chrom(raw["chrom"]).isin(keep)]
        is_drop = raw["consCallType"].str.strip().str.upper().isin(drop)
        dropped += int(is_drop.sum())
        raw = raw[~is_drop]
        blank = raw.isna().any(axis=1)
        if blank.any():
            raise ValueError(f"{path}: {int(blank.sum())} calls have a blank consensus field")
        unknown = set(raw["consCallType"].str.strip().str.upper()) - known
        if unknown:
            raise ValueError(f"{path}: unrecognized consCallType values {sorted(unknown)}")
        pieces.append(standardize(raw, person_id="sampleId", chrom="chrom", start="consStart", end="consEnd",
                                  type="consCallType", del_values=del_values, dup_values=dup_values))
    calls = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=COLUMNS)
    if int_ids:
        calls["person_id"] = calls["person_id"].astype("int64")
    calls.attrs["dropped"] = dropped
    return calls


def sizes(calls: pd.DataFrame) -> pd.Series:
    """Length of each CNV in bp."""
    return calls["end"] - calls["start"]


def filter_calls(calls: pd.DataFrame, min_size: int = 0, max_size: int = None, min_sites: int = 0,
                 chroms=AUTOSOMES, types=TYPES, people=None) -> pd.DataFrame:
    """Keep CNVs with min_size <= length (bp) [<= max_size], at least `min_sites` probes (needs a
    `sites` column), on `chroms`, of `types`, and (if given) carried by `people`."""
    length = sizes(calls)
    keep = (length >= min_size) & calls["chrom"].isin([str(c) for c in chroms]) & calls["type"].isin(types)
    if max_size is not None:
        keep &= length <= max_size
    if min_sites:
        keep &= calls["sites"] >= min_sites
    if people is not None:
        keep &= calls["person_id"].isin(people)
    return calls[keep].reset_index(drop=True)


def covering(calls: pd.DataFrame, chrom, pos: int) -> pd.DataFrame:
    """CNVs that cover position `pos` on `chrom` (start <= pos <= end, PLINK-style 1-based inclusive
    coordinates), e.g. the CNVs spanning a SNP. Use the calls' genome build (hg38 for the AoU arrays)."""
    c = _chrom(pd.Series([chrom])).iloc[0]
    hit = calls["chrom"].eq(c) & calls["start"].le(pos) & calls["end"].ge(pos)
    return calls[hit].reset_index(drop=True)


def merge_overlaps(calls: pd.DataFrame) -> pd.DataFrame:
    """Merge overlapping CNVs of the same type in the same person into one CNV.

    Callers can emit overlapping or nested calls; merging keeps those bases from being counted twice
    in the Mb burden. CNVs that only touch (start == previous end) are merged too.
    """
    if calls.empty:
        return calls[COLUMNS].copy()
    key = ["person_id", "type", "chrom"]
    s = calls[COLUMNS].sort_values(key + ["start", "end"]).reset_index(drop=True)
    grouped = [s[k] for k in key]
    # Furthest end seen so far in this person/type/chrom, before the current CNV
    prev_end = s.groupby(key, sort=False)["end"].cummax().groupby(grouped, sort=False).shift()
    block = (prev_end.isna() | (s["start"] > prev_end)).cumsum()
    merged = s.groupby(block, sort=False).agg(
        person_id=("person_id", "first"), chrom=("chrom", "first"),
        start=("start", "min"), end=("end", "max"), type=("type", "first"),
    )
    return merged[COLUMNS].reset_index(drop=True)


def burden(calls: pd.DataFrame, people) -> pd.DataFrame:
    """Per-person CNV burden, after merging overlapping calls.

    Returns a DataFrame indexed by person_id (every person in `people`, in order, 0 for people with
    no CNVs) with:
      del_mb, dup_mb, cnv_mb  total Mb deleted / duplicated / either
      del_n, dup_n, cnv_n     number of CNVs (merged)
    Filter the calls first (size, chromosomes, QC) to get the burden of a subset, e.g. CNVs > 1 Mb.
    CNVs carried by people not in `people` are ignored.
    """
    people = pd.Index(people, name="person_id")
    if not people.is_unique:
        raise ValueError("people has duplicate IDs")
    if len(calls) and not calls["person_id"].isin(people).any():
        raise ValueError("None of the CNV carriers are in `people`: check that the IDs match "
                         f"(calls: {calls['person_id'].dtype}, people: {people.dtype})")
    merged = merge_overlaps(calls[calls["person_id"].isin(people)])
    merged["mb"] = sizes(merged) / 1e6
    mb = merged.pivot_table(index="person_id", columns="type", values="mb", aggfunc="sum")
    n = merged.pivot_table(index="person_id", columns="type", values="mb", aggfunc="count")
    out = pd.DataFrame(index=people)
    for t in TYPES:
        out[f"{t.lower()}_mb"] = mb[t].reindex(people).fillna(0.0).to_numpy() if t in mb else 0.0
        out[f"{t.lower()}_n"] = n[t].reindex(people).fillna(0).astype("int64").to_numpy() if t in n else 0
    out["cnv_mb"] = out["del_mb"] + out["dup_mb"]
    out["cnv_n"] = out["del_n"] + out["dup_n"]
    return out[["del_mb", "dup_mb", "cnv_mb", "del_n", "dup_n", "cnv_n"]]
