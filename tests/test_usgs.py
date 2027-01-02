import pandas as pd

from hydroreport import usgs


def test_flow_readings_skip_gaps_and_repeats():
    text = "\n".join(
        [
            "# a comment",
            "agency_cd\tsite_no\tdatetime\ttz_cd\t1_00060\t1_00060_cd",
            "5s\t15s\t20d\t6s\t14n\t10s",
            "USGS\t07105945\t2015-05-01 00:00\tMDT\t25.0\tA:e",
            "USGS\t07105945\t2015-05-01 00:15\tMDT\tIce\tA",
            "USGS\t07105945\t2015-05-01 00:30\tMDT\t24.4\tA",
            "USGS\t07105945\t2015-05-01 00:30\tMDT\t24.4\tA",
        ]
    )
    flow = usgs.parse_flows(text)
    assert flow.to_dict() == {pd.Timestamp("2015-05-01 00:00"): 25.0, pd.Timestamp("2015-05-01 00:30"): 24.4}
    assert usgs.parse_flows("# no data").empty
