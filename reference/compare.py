"""Compute result rows in Python Polars for the local comparison runner."""

import datetime
import json
import pathlib
import sys

import polars as pl


def cases(data):
    df = pl.DataFrame(
        data,
        schema_overrides={
            "x": pl.Int32,
            "y": pl.Int32,
            "g": pl.String,
            "flag": pl.Boolean,
        },
    )
    x, y, flag = pl.col("x"), pl.col("y"), pl.col("flag")
    return {
        "project": df.select(
            x + y, (x * 3 - 1).alias("price"), x.is_null().alias("null")
        ),
        "compare": df.select(
            x == y, x.eq_missing(y).alias("same"), x.is_in([0, 2, None]).alias("in")
        ),
        "math": df.select(x % 3, (x // -3).alias("floor"), x.clip(-2, 4).alias("clip")),
        "logic": df.select(
            flag & (x > 1), (flag | (y < 1)).alias("either"), (~flag).alias("inverse")
        ),
        "when": df.select(pl.when(flag).then(x).otherwise(y)),
        "filter": df.filter(x > 0, y.is_not_null()).select("g", "x"),
        "reductions": df.select(
            x.sum(),
            x.mean().alias("mean"),
            x.std().alias("std"),
            x.median().alias("median"),
            x.n_unique().alias("unique"),
            x.quantile(0.33, "linear").alias("q"),
            x.count().alias("count"),
            pl.len(),
        ),
        "fill": df.select(
            x.forward_fill(limit=2),
            x.backward_fill().alias("back"),
            x.interpolate().alias("interpolated"),
        ),
        "cum": df.select(
            x.cum_sum(),
            x.cum_min().alias("min"),
            x.cum_count().alias("count"),
            x.cum_max(reverse=True).alias("max"),
        ),
        "rolling": df.select(
            x.rolling_sum(4, min_samples=2),
            x.rolling_mean(3, min_samples=1, center=True).alias("mean"),
            x.rolling_max(2).alias("max"),
        ),
        "shift": df.select(
            x.shift(-2),
            x.diff().alias("diff"),
            x.shift(1, fill_value=0).alias("previous"),
        ),
        "rank": df.select(
            x.rank(),
            x.rank("dense", descending=True).alias("dense"),
            x.rank("ordinal").alias("ordinal"),
        ),
        "horizontal": df.select(
            pl.sum_horizontal("x", "y"),
            pl.mean_horizontal("x", "y").alias("avg"),
            pl.coalesce("x", "y", 9).alias("first"),
        ),
        "sort": df.sort(
            ["g", "x"],
            descending=[False, True],
            nulls_last=[False, True],
            maintain_order=True,
        ),
        "group": df.group_by("g", maintain_order=True).agg(
            x.sum(),
            y.mean(),
            x.filter(flag).sum().alias("subtotal"),
            x.alias("xs"),
            pl.len(),
        ),
        "groupKeys": df.group_by(["g", "flag"], maintain_order=True).agg(
            x.first(), y.last(), pl.len()
        ),
        "window": df.select(
            x.sum().over("g"), y.cum_sum().over("g"), x.rank().over("g").alias("rank")
        ),
        "ordered": df.select(
            x.cum_sum().over("g", order_by="y"), y.shift().over("g", order_by="x")
        ),
        "distinct": df.unique(subset=["g", "x"], keep="last", maintain_order=True),
        "dedup": df.select(x.is_unique(), x.is_duplicated().alias("dup")),
        "lists": df.select(
            pl.concat_list("x", "y").list.sum(), pl.concat_list("y", "x").list.first()
        ),
        "nested": df.select(pl.struct("x", "y").alias("obj")).unnest("obj"),
        "summary": df.lazy()
        .filter(x.is_not_null())
        .with_columns((x * y).alias("total"))
        .group_by("g", maintain_order=True)
        .agg(pl.col("total").sum(), pl.len())
        .sort("g")
        .collect(),
    }


def relational():
    left = pl.DataFrame({"id": [1, 2, 2, None], "v": ["a", "b", "c", "d"]})
    right = pl.DataFrame({"id": [2, 2, 3, None], "v": ["x", "y", "z", "n"]})
    result = {}
    for how in ["inner", "left", "right", "full", "semi", "anti"]:
        for match in [False, True]:
            result[f"{how}-{int(match)}"] = left.join(
                right,
                on="id",
                how=how,
                nulls_equal=match,
                maintain_order="right_left" if how == "right" else "left_right",
            )
    events = pl.DataFrame({"t": [0, 1, 2, 3, 5, 6, 10, 11]})
    rates = pl.DataFrame({"t": [1, 1, 3, 7, 10], "rate": [1, 2, 3, 4, 5]})
    for strategy in ["backward", "forward", "nearest"]:
        for exact in [False, True]:
            result[f"{strategy}-{int(exact)}"] = events.join_asof(
                rates,
                on="t",
                strategy=strategy,
                allow_exact_matches=exact,
                tolerance=3,
            )
    for closed in ["left", "right", "none", "both"]:
        result["dynamic-" + closed] = events.group_by_dynamic(
            "t", every="3i", period="4i", closed=closed
        ).agg(pl.len())
    other = pl.DataFrame(
        {"key": ["a", "b", "a", "b"], "tag": ["x", "x", "y", "x"], "v": [2, 1, 3, 4]}
    )
    result["pivot"] = other.pivot(
        on="tag", index="key", values="v", aggregate_function="sum"
    )
    result["unpivot"] = result["pivot"].unpivot(index="key")
    result["explode"] = pl.DataFrame({"v": [[1, None], [], [2], None]}).explode("v")
    text = pl.DataFrame({"s": [" New York ", "東京", "aabb", "🤗ß", None]})
    s = pl.col("s").str
    result["text"] = text.select(
        s.len_chars(),
        s.len_bytes().alias("bytes"),
        s.strip_chars().alias("clean"),
        s.slice(-2).alias("slice"),
        s.contains("a+").alias("a"),
    )
    return result


def compare_files(folder):
    expected = [
        {
            "id": 9007199254740993,
            "x": 1,
            "name": "café",
            "items": [1, None],
            "when": datetime.date(2024, 2, 29),
        },
        {"id": -7, "x": 2, "name": None, "items": [], "when": None},
        {
            "id": None,
            "x": 3,
            "name": "",
            "items": None,
            "when": datetime.date(1969, 12, 31),
        },
    ]
    for fmt, reader in [("parquet", pl.read_parquet), ("ipc", pl.read_ipc)]:
        path = folder / ("ts." + fmt)
        frame = reader(path)
        assert frame.to_dicts() == expected, (fmt, frame)
        target = folder / ("py." + fmt)
        if fmt == "parquet":
            frame.write_parquet(target, compression="snappy")
        else:
            frame.write_ipc(target)


if __name__ == "__main__":
    payload = json.load(sys.stdin)
    results = [cases(data) for data in payload]
    results.append(relational())
    compare_files(pathlib.Path(sys.argv[1]))
    json.dump(
        {
            "version": pl.__version__,
            "cases": [
                {
                    name: {
                        "rows": df.rows(),
                        "columns": df.columns,
                        "types": [str(t) for t in df.dtypes],
                    }
                    for name, df in batch.items()
                }
                for batch in results
            ],
        },
        sys.stdout,
        allow_nan=False,
    )
