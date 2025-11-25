from __future__ import annotations

"""
Small helper for inspecting Dallas Building Permits datasets used by
warranty_hunter.py. This is for debugging / exploration only.
"""

from sodapy import Socrata


def main() -> None:
    client = Socrata("www.dallasopendata.com", None)

    dataset_ids = [
        "azf5-sdcr",  # FY 2011-2012
        "fs84-rv8z",  # FY 2013-2014
        "rzm4-tcqx",  # FY 2015-2016
        "w2uy-zn9f",  # FY 2017-2018
        "e7gq-4sah",  # recent years
    ]

    where_2011_2013 = "issued_date between '2011-01-01T00:00:00' and '2013-12-31T23:59:59'"
    where_recent = "issued_date between '2019-01-01T00:00:00' and '2025-12-31T23:59:59'"
    roof_clause = (
        "upper(work_description) like '%ROOF%' OR "
        "upper(work_description) like '%REROOF%' OR "
        "upper(work_description) like '%NEW ROOF%' OR "
        "upper(work_description) like '%ROOF REPLACEMENT%'"
    )

    for ds in dataset_ids:
        print(f"=== Dataset {ds} ===")
        # Count all rows in 2011-2013 window
        rows_all = client.get(ds, where=where_2011_2013, select="count(1) as c")
        print("2011-2013 total:", rows_all)

        # Look at top permit_type values in that window
        top_types = client.get(
            ds,
            where=where_2011_2013,
            select="permit_type, count(1) as c",
            group="permit_type",
            order="c DESC",
            limit=25,
        )
        print("Top permit_type values (2011-2013):")
        for row in top_types:
            print(" ", row)

        # Peek a few raw rows to see fields
        sample = client.get(
            ds,
            where=where_2011_2013,
            select="permit_number,issued_date,permit_type,work_description,land_use,value,area,street_address",
            limit=5,
        )
        print("Sample rows:", sample)
        print()

    # Recent data: find which permit_type values are associated with roof-like descriptions
    recent_ds = "e7gq-4sah"
    print(f"=== Recent (2019+) roof-like patterns in {recent_ds} ===")
    roof_recent = client.get(
        recent_ds,
        where=f"{where_recent} AND ({roof_clause})",
        select="permit_type, count(1) as c",
        group="permit_type",
        order="c DESC",
        limit=30,
    )
    print("Roof-like rows (count by permit_type):")
    if not roof_recent:
        print("  NONE")
    else:
        for row in roof_recent:
            print(" ", row)

    roof_recent_total = client.get(
        recent_ds, where=f"{where_recent} AND ({roof_clause})", select="count(1) as c"
    )
    print("Total roof-like rows 2019+: ", roof_recent_total)

    roof_recent_sample = client.get(
        recent_ds,
        where=f"{where_recent} AND ({roof_clause})",
        select="permit_number,issued_date,permit_type,work_description,land_use,value,area,street_address",
        limit=5,
    )
    print("Sample roof-like rows 2019+: ", roof_recent_sample)

    # Any roof-like rows at all in the recent dataset (no date filter)
    roof_any = client.get(
        recent_ds,
        where=roof_clause,
        select="permit_number,issued_date,permit_type,work_description",
        limit=5,
    )
    count_any = client.get(recent_ds, where=roof_clause, select="count(1) as c")
    print("Total roof-like rows (all years) in recent dataset:", count_any)
    print("Sample roof-like rows (all years):", roof_any)


if __name__ == "__main__":
    main()
